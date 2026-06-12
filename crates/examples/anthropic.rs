// TLSNotary probe against api.anthropic.com — adapted from the attestation example.
// Phases: notarize (in-process notary over duplex socket, MPC-TLS to the real API),
// present (redact x-api-key, reveal everything else), verify (offline, Mozilla roots).
// Prints timings and artifact sizes. Exit 0 = the full prove/present/verify loop held.

use std::{env, future::IntoFuture, time::Instant};

use anyhow::Result;
use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
use http_body_util::Full;
use hyper::{Request, StatusCode, body::Bytes};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};
use tracing::info;

use tlsn::{
    Session,
    attestation::{
        Attestation, AttestationConfig, CryptoProvider, Secrets,
        presentation::{Presentation, PresentationOutput},
        request::{Request as AttestationRequest, RequestConfig},
        signing::{Secp256k1Signer, VerifyingKey},
    },
    config::{
        prove::ProveConfig, prover::ProverConfig, tls::TlsClientConfig,
        tls_commit::mpc::MpcTlsConfig, verifier::VerifierConfig,
    },
    connection::{CertBinding, ConnectionInfo, HandshakeData, ServerName, TranscriptLength},
    prover::ProverOutput,
    transcript::{ContentType, TranscriptCommitConfig},
    verifier::{ServerCertVerifier, VerifierCommitStart, VerifierOutput},
    webpki::RootCertStore,
};
use tlsn_formats::http::{DefaultHttpCommitter, HttpCommit, HttpTranscript};

// PROBE_STYLE=openrouter (default: openrouter.ai, Bearer auth, OpenAI body) or
// PROBE_STYLE=anthropic (api.anthropic.com, x-api-key + anthropic-version).
// PROBE_DOMAIN/PROBE_PATH/PROBE_MODEL/PROBE_API_KEY override the defaults.
const MAX_SENT_DATA: usize = 1 << 12;
const MAX_RECV_DATA: usize = 1 << 14;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let (notary_socket, prover_socket) = tokio::io::duplex(1 << 23);
    let notary_task = tokio::spawn(notary(notary_socket));

    let t0 = Instant::now();
    let (attestation, secrets) = prove(prover_socket).await?;
    let t_prove = t0.elapsed();
    notary_task.await??;

    let t1 = Instant::now();
    let presentation = present(&attestation, &secrets)?;
    let t_present = t1.elapsed();

    let presentation_bytes = bincode::serialize(&presentation)?;
    std::fs::write("anthropic-presentation.tlsn", &presentation_bytes)?;

    let t2 = Instant::now();
    verify(&presentation_bytes)?;
    let t_verify = t2.elapsed();

    println!("=== PROBE MEASUREMENTS ===");
    println!("notarize (MPC-TLS + attestation): {:.2?}", t_prove);
    println!("present (build redacted proof):   {:.2?}", t_present);
    println!("verify (offline):                 {:.2?}", t_verify);
    println!(
        "sizes: attestation={}B secrets={}B presentation={}B",
        bincode::serialize(&attestation)?.len(),
        bincode::serialize(&secrets)?.len(),
        presentation_bytes.len()
    );
    println!("PROBE_RESULT: SUCCESS");
    Ok(())
}

async fn prove<S: AsyncWrite + AsyncRead + Send + Sync + Unpin + 'static>(
    socket: S,
) -> Result<(Attestation, Secrets)> {
    let style = env::var("PROBE_STYLE").unwrap_or_else(|_| "openrouter".into());
    let is_anthropic = style == "anthropic";
    let api_key = env::var("PROBE_API_KEY")
        .or_else(|_| env::var("OPENROUTER_API_KEY"))
        .expect("PROBE_API_KEY or OPENROUTER_API_KEY must be set");
    let server_domain = env::var("PROBE_DOMAIN").unwrap_or_else(|_| {
        if is_anthropic {
            "api.anthropic.com".into()
        } else {
            "openrouter.ai".into()
        }
    });

    let session = Session::new(socket.compat());
    let (driver, mut handle) = session.split();
    let driver_task = tokio::spawn(driver);

    let prover = handle
        .new_prover(ProverConfig::builder().build()?)?
        .commit(
            MpcTlsConfig::builder()
                .max_sent_data(MAX_SENT_DATA)
                .max_recv_data(MAX_RECV_DATA)
                .build()?,
        )
        .await?;

    let client_socket = tokio::net::TcpStream::connect((server_domain.as_str(), 443)).await?;

    let (tls_connection, prover) = prover.connect(
        TlsClientConfig::builder()
            .server_name(ServerName::Dns(server_domain.as_str().try_into()?))
            .root_store(RootCertStore::mozilla())
            .build()?,
        client_socket.compat(),
    )?;
    let tls_connection = TokioIo::new(tls_connection.compat());

    let prover_task = tokio::spawn(prover.into_future());

    let (mut request_sender, connection) =
        hyper::client::conn::http1::handshake(tls_connection).await?;
    tokio::spawn(connection);

    let model = env::var("PROBE_MODEL").unwrap_or_else(|_| {
        if is_anthropic {
            "claude-haiku-4-5-20251001".into()
        } else {
            "anthropic/claude-3.5-haiku".into()
        }
    });
    let body = serde_json::json!({
        "model": model,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Reply with exactly: TLSNOTARY_PROBE_OK"}]
    })
    .to_string();

    let path = env::var("PROBE_PATH").unwrap_or_else(|_| {
        if is_anthropic {
            "/v1/messages".into()
        } else {
            "/api/v1/chat/completions".into()
        }
    });
    let mut request_builder = Request::builder()
        .method("POST")
        .uri(&path)
        .header("Host", server_domain.as_str())
        .header("Accept", "application/json")
        .header("Accept-Encoding", "identity")
        .header("Connection", "close")
        .header("Content-Type", "application/json");
    request_builder = if is_anthropic {
        request_builder
            .header("anthropic-version", "2023-06-01")
            .header("x-api-key", api_key)
    } else {
        request_builder.header("Authorization", format!("Bearer {api_key}"))
    };
    let request = request_builder.body(Full::new(Bytes::from(body)))?;

    info!("sending request to {server_domain}{path}");
    let response = request_sender.send_request(request).await?;
    let status = response.status();
    info!("response status: {status}");
    assert!(status == StatusCode::OK, "non-200 from API: {status}");

    let mut prover = prover_task.await??;

    let transcript = HttpTranscript::parse(prover.transcript())?;
    let body_bytes = transcript.responses[0]
        .body
        .as_ref()
        .unwrap()
        .content_data();
    info!("response body: {}", String::from_utf8_lossy(&body_bytes));

    let mut builder = TranscriptCommitConfig::builder(prover.transcript());
    DefaultHttpCommitter::default().commit_transcript(&mut builder, &transcript)?;
    let transcript_commit = builder.build()?;

    let mut builder = RequestConfig::builder();
    builder.transcript_commit(transcript_commit);
    let request_config = builder.build()?;

    let mut builder = ProveConfig::builder(prover.transcript());
    if let Some(config) = request_config.transcript_commit() {
        builder.transcript_commit(config.clone());
    }
    let disclosure_config = builder.build()?;

    let ProverOutput {
        transcript_commitments,
        transcript_secrets,
        ..
    } = prover.prove(&disclosure_config).await?;

    let prover_transcript = prover.transcript().clone();
    let tls_transcript = prover.tls_transcript().clone();
    prover.close().await?;

    let mut builder = AttestationRequest::builder(&request_config);
    builder
        .server_name(ServerName::Dns(server_domain.as_str().try_into().unwrap()))
        .handshake_data(HandshakeData {
            certs: tls_transcript
                .server_cert_chain()
                .expect("server cert chain is present")
                .to_vec(),
            sig: tls_transcript
                .server_signature()
                .expect("server signature is present")
                .clone(),
            binding: tls_transcript.certificate_binding().clone(),
        })
        .transcript(prover_transcript)
        .transcript_commitments(transcript_secrets, transcript_commitments);

    let (request, secrets) = builder.build(&CryptoProvider::default())?;

    handle.close();
    let mut socket = driver_task.await??;

    let request_bytes = bincode::serialize(&request)?;
    socket.write_all(&request_bytes).await?;
    socket.close().await?;

    let mut attestation_bytes = Vec::new();
    socket.read_to_end(&mut attestation_bytes).await?;
    let attestation: Attestation = bincode::deserialize(&attestation_bytes)?;

    let provider = CryptoProvider::default();
    request.validate(&attestation, &provider)?;

    Ok((attestation, secrets))
}

fn present(attestation: &Attestation, secrets: &Secrets) -> Result<Presentation> {
    let transcript = HttpTranscript::parse(secrets.transcript())?;
    let mut builder = secrets.transcript_proof_builder();

    let request = &transcript.requests[0];
    builder.reveal_sent(request.without_data())?;
    builder.reveal_sent(&request.request.target)?;
    for header in &request.headers {
        if header.name.as_str().eq_ignore_ascii_case("authorization")
            || header.name.as_str().eq_ignore_ascii_case("x-api-key")
        {
            // Reveal the header name only — the key value stays committed but hidden.
            builder.reveal_sent(header.without_value())?;
        } else {
            builder.reveal_sent(header)?;
        }
    }
    if let Some(body) = &request.body {
        builder.reveal_sent(body)?;
    }

    let response = &transcript.responses[0];
    builder.reveal_recv(response.without_data())?;
    for header in &response.headers {
        builder.reveal_recv(header)?;
    }
    builder.reveal_recv(response.body.as_ref().unwrap())?;

    let transcript_proof = builder.build()?;

    let provider = CryptoProvider::default();
    let mut builder = attestation.presentation_builder(&provider);
    builder
        .identity_proof(secrets.identity_proof())
        .transcript_proof(transcript_proof);

    Ok(builder.build()?)
}

fn verify(presentation_bytes: &[u8]) -> Result<()> {
    let presentation: Presentation = bincode::deserialize(presentation_bytes)?;

    let crypto_provider = CryptoProvider {
        cert: ServerCertVerifier::new(&RootCertStore::mozilla())?,
        ..Default::default()
    };

    let VerifyingKey {
        alg,
        data: key_data,
    } = presentation.verifying_key();
    println!("verifying with {alg} notary key: {}", hex::encode(key_data));

    let PresentationOutput {
        server_name,
        connection_info,
        transcript,
        ..
    } = presentation.verify(&crypto_provider).unwrap();

    let time = chrono::DateTime::UNIX_EPOCH
        + std::time::Duration::from_secs(connection_info.time);
    let server_name = server_name.unwrap();
    let mut partial_transcript = transcript.unwrap();
    partial_transcript.set_unauthed(b'X');

    println!("VERIFIED: session with {server_name} at {time}");
    println!(
        "sent (redactions shown as X):\n{}",
        String::from_utf8_lossy(partial_transcript.sent_unsafe())
    );
    println!(
        "received:\n{}",
        String::from_utf8_lossy(partial_transcript.received_unsafe())
    );
    Ok(())
}

async fn notary<S: AsyncWrite + AsyncRead + Send + Sync + Unpin + 'static>(
    socket: S,
) -> Result<()> {
    let session = Session::new(socket.compat());
    let (driver, mut handle) = session.split();
    let driver_task = tokio::spawn(driver);

    let verifier_config = VerifierConfig::builder()
        .root_store(RootCertStore::mozilla())
        .build()
        .unwrap();

    let verifier = match handle.new_verifier(verifier_config)?.commit().await? {
        VerifierCommitStart::Mpc(verifier) => verifier.accept().await?.run().await?,
        VerifierCommitStart::Proxy(verifier) => {
            verifier.reject(Some("expecting to use MPC-TLS")).await?;
            return Err(anyhow::anyhow!("protocol configuration rejected"));
        }
    };

    let (
        VerifierOutput {
            transcript_commitments,
            ..
        },
        verifier,
    ) = verifier.verify().await?.accept().await?;

    let tls_transcript = verifier.tls_transcript().clone();
    verifier.close().await?;

    let sent_len = tls_transcript
        .sent()
        .iter()
        .filter_map(|record| {
            if let ContentType::ApplicationData = record.typ {
                Some(record.ciphertext.len())
            } else {
                None
            }
        })
        .sum::<usize>();

    let recv_len = tls_transcript
        .recv()
        .iter()
        .filter_map(|record| {
            if let ContentType::ApplicationData = record.typ {
                Some(record.ciphertext.len())
            } else {
                None
            }
        })
        .sum::<usize>();

    handle.close();
    let mut socket = driver_task.await??;

    let mut request_bytes = Vec::new();
    socket.read_to_end(&mut request_bytes).await?;
    let request: AttestationRequest = bincode::deserialize(&request_bytes)?;

    // Ephemeral notary signing key for the probe. A production notary holds a
    // long-lived key whose pubkey is what registries pin.
    let signing_key = k256::ecdsa::SigningKey::from_bytes(&[1u8; 32].into())?;
    let signer = Box::new(Secp256k1Signer::new(&signing_key.to_bytes())?);
    let mut provider = CryptoProvider::default();
    provider.signer.set_signer(signer);

    let mut att_config_builder = AttestationConfig::builder();
    att_config_builder.supported_signature_algs(Vec::from_iter(provider.signer.supported_algs()));
    let att_config = att_config_builder.build()?;

    let CertBinding::V1_2(binding) = tls_transcript.certificate_binding() else {
        panic!("unsupported cert binding version");
    };
    let mut builder = Attestation::builder(&att_config).accept_request(request)?;
    builder
        .connection_info(ConnectionInfo {
            time: tls_transcript.time(),
            version: tls_transcript.version(),
            transcript_length: TranscriptLength {
                sent: sent_len as u32,
                received: recv_len as u32,
            },
        })
        .server_ephemeral_key(binding.server_ephemeral_key.clone())
        .transcript_commitments(transcript_commitments);

    let attestation = builder.build(&provider)?;

    let attestation_bytes = bincode::serialize(&attestation)?;
    socket.write_all(&attestation_bytes).await?;
    socket.close().await?;

    Ok(())
}

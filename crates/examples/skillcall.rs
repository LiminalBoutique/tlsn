// skill-attest prover/verifier CLI (M2, +M3 Phase 3a out-of-process notary).
//   call --body-file F --out-presentation P --out-meta M [--notary HOST:PORT]
//       POSTs the JSON body in F to the configured LLM endpoint through MPC-TLS,
//       writes a portable presentation (credential header value redacted, all
//       else revealed) and a meta JSON {status, response_body, notarize_ms,
//       presentation_bytes, notary}. Without --notary (or NOTARY_ADDR) the
//       notary runs in-process (M2 demo posture, deterministic dev key); with
//       it, the prover connects to a standalone notary process over TCP — the
//       same seam a Nitro-enclave notary will occupy over vsock (M3 Phase 3b).
//   notary [--listen ADDR] [--pubkey-file P]
//       Standalone notary server (default 127.0.0.1:7047). Generates an
//       ephemeral secp256k1 signing key at startup (never leaves the process —
//       the same key posture the enclave will have, where NSM attestation binds
//       the pubkey), prints {listening, notary_pubkey} JSON to stdout, then
//       serves MPC-TLS notarization sessions serially (one at a time bounds
//       garbled-circuit memory; the eval harness drives calls serially anyway).
//   verify --presentation P
//       Offline-verifies P against Mozilla roots, prints JSON
//       {server_name, time_unix, notary_key, sent, recv} to stdout. Exit 1 on failure.
// Env: PROBE_STYLE=openrouter|anthropic, PROBE_DOMAIN, PROBE_PATH,
//      PROBE_API_KEY | OPENROUTER_API_KEY, MAX_SENT, MAX_RECV, NOTARY_ADDR.

use std::{env, future::IntoFuture, time::Instant};

use anyhow::Result;
use futures::io::{AsyncReadExt as _, AsyncWriteExt as _};
use http_body_util::Full;
use hyper::{Request, body::Bytes};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_util::compat::{FuturesAsyncReadCompatExt, TokioAsyncReadCompatExt};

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

fn max_sent() -> usize {
    env::var("MAX_SENT").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 14)
}
fn max_recv() -> usize {
    env::var("MAX_RECV").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 14)
}

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr).init();
    let sub = env::args().nth(1).unwrap_or_default();
    match sub.as_str() {
        "call" => {
            // trim_end: a trailing newline in the body file becomes a 1-byte
            // uncommitted range that breaks presentation building.
            let body = std::fs::read_to_string(arg("--body-file").expect("--body-file"))?
                .trim_end()
                .to_string();
            let out_p = arg("--out-presentation").expect("--out-presentation");
            let out_m = arg("--out-meta").expect("--out-meta");
            run_call(body, &out_p, &out_m).await
        }
        "notary" => {
            let listen = arg("--listen").unwrap_or_else(|| "127.0.0.1:7047".into());
            run_notary(&listen, arg("--pubkey-file")).await
        }
        "verify" => run_verify(&arg("--presentation").expect("--presentation")),
        _ => {
            eprintln!("usage: skillcall call --body-file F --out-presentation P --out-meta M [--notary HOST:PORT] | skillcall notary [--listen ADDR] [--pubkey-file P] | skillcall verify --presentation P");
            std::process::exit(2);
        }
    }
}

async fn run_call(body: String, out_presentation: &str, out_meta: &str) -> Result<()> {
    let notary_addr = arg("--notary").or_else(|| env::var("NOTARY_ADDR").ok());

    let t0 = Instant::now();
    let (attestation, secrets, status, response_body, notary_mode) = match &notary_addr {
        // Out-of-process notary (M3 Phase 3a): same Session protocol, the duplex
        // is replaced by a TCP stream to a standalone notary. NODELAY matters:
        // MPC-TLS is round-trip chatty and Nagle stalls it.
        Some(addr) => {
            let socket = tokio::net::TcpStream::connect(addr.as_str()).await?;
            socket.set_nodelay(true)?;
            let (attestation, secrets, status, response_body) = prove(socket, body).await?;
            (attestation, secrets, status, response_body, format!("tcp://{addr}"))
        }
        // In-process notary (M2 demo posture). 64MB duplex: larger max_sent
        // limits multiply garbled-circuit preprocessing volume between
        // in-process prover and notary.
        None => {
            let (notary_socket, prover_socket) = tokio::io::duplex(1 << 26);
            let notary_task = tokio::spawn(notary_session(notary_socket, dev_signing_key()?));
            let (attestation, secrets, status, response_body) = prove(prover_socket, body).await?;
            notary_task.await??;
            (attestation, secrets, status, response_body, "in-process".to_string())
        }
    };
    let notarize_ms = t0.elapsed().as_millis();

    let presentation = present(&attestation, &secrets)?;
    let presentation_bytes = bincode::serialize(&presentation)?;
    std::fs::write(out_presentation, &presentation_bytes)?;

    let meta = serde_json::json!({
        "status": status,
        "response_body": response_body,
        "notarize_ms": notarize_ms,
        "presentation_bytes": presentation_bytes.len(),
        "notary": notary_mode,
    });
    std::fs::write(out_meta, serde_json::to_string_pretty(&meta)?)?;
    println!("{}", meta);
    Ok(())
}

/// Deterministic dev key — M2 in-process demo posture only. The out-of-process
/// notary never uses this; it generates an ephemeral key (see run_notary).
fn dev_signing_key() -> Result<k256::ecdsa::SigningKey> {
    Ok(k256::ecdsa::SigningKey::from_bytes(&[1u8; 32].into())?)
}

/// Ephemeral per-process signing key, seeded from the OS CSPRNG. No new deps:
/// /dev/urandom is fine on the Linux/macOS hosts this runs on, and matches the
/// enclave posture (key generated inside the notary boundary, never persisted).
fn ephemeral_signing_key() -> Result<k256::ecdsa::SigningKey> {
    use std::io::Read as _;
    let mut f = std::fs::File::open("/dev/urandom")?;
    loop {
        let mut bytes = [0u8; 32];
        f.read_exact(&mut bytes)?;
        // from_bytes rejects 0 and >= group order — negligible probability, retry.
        if let Ok(key) = k256::ecdsa::SigningKey::from_bytes(&bytes.into()) {
            return Ok(key);
        }
    }
}

/// Standalone notary server (M3 Phase 3a). One ephemeral key per process; the
/// pubkey is announced on stdout (and optionally written to --pubkey-file) so
/// the runner can pin it. Sessions are served serially: one MPC session at a
/// time bounds garbled-circuit memory, and the eval harness is serial anyway.
async fn run_notary(listen: &str, pubkey_file: Option<String>) -> Result<()> {
    let signing_key = ephemeral_signing_key()?;
    let pubkey_hex = hex::encode(signing_key.verifying_key().to_sec1_bytes());
    if let Some(path) = &pubkey_file {
        std::fs::write(path, &pubkey_hex)?;
    }
    let listener = tokio::net::TcpListener::bind(listen).await?;
    println!(
        "{}",
        serde_json::json!({
            "listening": listen,
            "notary_pubkey_alg": "secp256k1",
            "notary_pubkey": pubkey_hex,
        })
    );
    // Per-session hard timeout: a dead/wedged peer socket can leave the MPC
    // session blocked forever (mux negotiation on a half-open connection never
    // errors), and with a serial accept loop that is a one-packet DoS — caught
    // live by the rude-disconnect test. Timeout drops the session future
    // (closing the socket) and the loop accepts the next connection.
    let session_timeout = std::time::Duration::from_secs(
        env::var("NOTARY_SESSION_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120),
    );
    loop {
        let (socket, peer) = listener.accept().await?;
        socket.set_nodelay(true)?;
        match tokio::time::timeout(session_timeout, notary_session(socket, signing_key.clone()))
            .await
        {
            Ok(Ok(())) => {}
            Ok(Err(e)) => eprintln!("notary: session from {peer} failed: {e:#}"),
            Err(_) => eprintln!(
                "notary: session from {peer} timed out after {}s — dropped",
                session_timeout.as_secs()
            ),
        }
    }
}

async fn prove<S: AsyncWrite + AsyncRead + Send + Sync + Unpin + 'static>(
    socket: S,
    body: String,
) -> Result<(Attestation, Secrets, u16, String)> {
    let style = env::var("PROBE_STYLE").unwrap_or_else(|_| "openrouter".into());
    let is_anthropic = style == "anthropic";
    let api_key = env::var("PROBE_API_KEY")
        .or_else(|_| env::var("OPENROUTER_API_KEY"))
        .expect("PROBE_API_KEY or OPENROUTER_API_KEY must be set");
    let server_domain = env::var("PROBE_DOMAIN").unwrap_or_else(|_| {
        if is_anthropic { "api.anthropic.com".into() } else { "openrouter.ai".into() }
    });
    let path = env::var("PROBE_PATH").unwrap_or_else(|_| {
        if is_anthropic { "/v1/messages".into() } else { "/api/v1/chat/completions".into() }
    });

    let session = Session::new(socket.compat());
    let (driver, mut handle) = session.split();
    let driver_task = tokio::spawn(driver);

    let prover = handle
        .new_prover(ProverConfig::builder().build()?)?
        .commit(
            MpcTlsConfig::builder()
                .max_sent_data(max_sent())
                .max_recv_data(max_recv())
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

    let response = request_sender.send_request(request).await?;
    let status = response.status().as_u16();

    let mut prover = prover_task.await??;

    let transcript = HttpTranscript::parse(prover.transcript())?;
    let response_body = transcript.responses[0]
        .body
        .as_ref()
        .map(|b| String::from_utf8_lossy(&b.content_data()).to_string())
        .unwrap_or_default();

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

    Ok((attestation, secrets, status, response_body))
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

fn run_verify(presentation_path: &str) -> Result<()> {
    let presentation: Presentation =
        bincode::deserialize(&std::fs::read(presentation_path)?)?;

    let crypto_provider = CryptoProvider {
        cert: ServerCertVerifier::new(&RootCertStore::mozilla())?,
        ..Default::default()
    };

    let VerifyingKey { alg, data: key_data } = presentation.verifying_key();
    let notary_key = hex::encode(key_data);
    let alg = format!("{alg}");

    let PresentationOutput {
        server_name,
        connection_info,
        transcript,
        ..
    } = match presentation.verify(&crypto_provider) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("VERIFY FAILED: {e}");
            std::process::exit(1);
        }
    };

    let mut partial_transcript = transcript.unwrap();
    partial_transcript.set_unauthed(b'X');

    let out = serde_json::json!({
        "server_name": server_name.map(|s| s.to_string()),
        "time_unix": connection_info.time,
        "notary_key_alg": alg,
        "notary_key": notary_key,
        "sent": String::from_utf8_lossy(partial_transcript.sent_unsafe()),
        "recv": String::from_utf8_lossy(partial_transcript.received_unsafe()),
    });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

async fn notary_session<S: AsyncWrite + AsyncRead + Send + Sync + Unpin + 'static>(
    socket: S,
    signing_key: k256::ecdsa::SigningKey,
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
        .filter_map(|r| matches!(r.typ, ContentType::ApplicationData).then(|| r.ciphertext.len()))
        .sum::<usize>();
    let recv_len = tls_transcript
        .recv()
        .iter()
        .filter_map(|r| matches!(r.typ, ContentType::ApplicationData).then(|| r.ciphertext.len()))
        .sum::<usize>();

    handle.close();
    let mut socket = driver_task.await??;

    let mut request_bytes = Vec::new();
    socket.read_to_end(&mut request_bytes).await?;
    let request: AttestationRequest = bincode::deserialize(&request_bytes)?;

    // Key is supplied by the caller: deterministic dev key for the in-process
    // demo path, ephemeral per-process key for the standalone server. M3 Phase
    // 3b moves this same keygen inside a Nitro enclave (NSM attests the pubkey).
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

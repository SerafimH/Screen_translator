use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tracing::{error, info, warn};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};

use crate::capture::CapturedFrame;
use crate::ocr::cluster_lines_into_blocks;
use crate::types::{AppConfig, OcrBlock, OcrMode, RecognizedLine, RecognizedWord, ScreenRect};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// RAII Guard for Windows Job Object.
/// Ensures all assigned child processes (Python helper) are killed when this object is closed
/// or when the Screen_translator process terminates unexpectedly.
pub struct JobObjectGuard(pub HANDLE);

unsafe impl Send for JobObjectGuard {}
unsafe impl Sync for JobObjectGuard {}

impl Drop for JobObjectGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

pub fn create_kill_on_close_job() -> Result<JobObjectGuard, String> {
    unsafe {
        let job = CreateJobObjectW(None, None)
            .map_err(|e| format!("CreateJobObjectW failed: {:?}", e))?;
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .map_err(|e| format!("SetInformationJobObject failed: {:?}", e))?;
        Ok(JobObjectGuard(job))
    }
}

pub fn assign_process_to_job(job: &JobObjectGuard, process: HANDLE) -> Result<(), String> {
    unsafe {
        AssignProcessToJobObject(job.0, process)
            .map_err(|e| format!("AssignProcessToJobObject failed: {:?}", e))
    }
}

/// Strips ANSI terminal escape sequences (colors, cursor movements, OSC titles, etc.) from a string.
pub fn strip_ansi_codes(s: &str) -> String {
    #[derive(PartialEq)]
    enum State {
        Ground,
        Escape,
        Csi,
        Osc,
        OscEscape,
    }

    let mut out = String::with_capacity(s.len());
    let mut state = State::Ground;

    for c in s.chars() {
        match state {
            State::Ground => {
                if c == '\x1b' {
                    state = State::Escape;
                } else {
                    out.push(c);
                }
            }
            State::Escape => match c {
                '[' => state = State::Csi,
                ']' => state = State::Osc,
                '\x20'..='\x7e' => state = State::Ground,
                '\x1b' => state = State::Escape,
                _ => {
                    state = State::Ground;
                    out.push(c);
                }
            },
            State::Csi => match c {
                '\x40'..='\x7e' => state = State::Ground,
                '\x20'..='\x3f' => {}
                '\x1b' => state = State::Escape,
                _ => {
                    state = State::Ground;
                    out.push(c);
                }
            },
            State::Osc => match c {
                '\x07' => state = State::Ground,
                '\x1b' => state = State::OscEscape,
                _ => {}
            },
            State::OscEscape => match c {
                '\\' => state = State::Ground,
                '\x1b' => state = State::OscEscape,
                _ => state = State::Osc,
            },
        }
    }

    out
}

fn is_empty_detection_notice(line: &str) -> bool {
    line.contains("[WARNING]")
        && line
            .trim_end()
            .ends_with("The text detection result is empty")
}

/// Resolve configured interpreters relative to the installation. Paths such as
/// Windows drive-relative paths depend on the process working directory.
fn interpreter_path(root: &Path, path: &Path) -> Result<PathBuf, String> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else if path
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
    {
        root.join(path)
    } else {
        return Err("python_path must be absolute or relative to the application directory".into());
    };
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!("Python interpreter not found: {}", path.display()))
    }
}

fn helper_command(exe_dir: &Path, root: &Path, cfg: &AppConfig) -> Result<Command, String> {
    let python = Path::new(&cfg.python_path);
    let standalone = if let Some(value) = &cfg.helper_path {
        let path = Path::new(value);
        if !path.is_absolute() || !path.is_file() {
            return Err("helper_path must be an absolute path to an existing OCR helper".into());
        }
        Some(path.to_path_buf())
    } else if python.is_absolute() {
        None
    } else {
        let mut candidates = vec![exe_dir.join("ocr_helper.exe")];
        if exe_dir != root {
            // PyInstaller writes development builds to dist/ in the source tree.
            candidates.extend(
                [
                    "ocr_helper.exe",
                    "ocr_helper/ocr_helper.exe",
                    "dist/ocr_helper.exe",
                ]
                .map(|path| root.join(path)),
            );
        }
        candidates.into_iter().find(|path| path.is_file())
    };
    if let Some(exe) = standalone {
        let mut cmd = Command::new(&exe);
        cmd.current_dir(exe.parent().expect("an absolute file has a parent"));
        return Ok(cmd);
    }

    let python = interpreter_path(root, python)?;
    let script = root.join("ocr_helper/server.py");
    if !script.is_file() {
        return Err(format!("OCR helper script not found: {}", script.display()));
    }
    let mut cmd = Command::new(python);
    cmd.arg(script).current_dir(root);
    Ok(cmd)
}

/// Converts BGRA8 frame pixels to raw BGR bytes (B, G, R order).
pub fn bgra_to_bgr(bgra: &[u8], width: u32, height: u32) -> Vec<u8> {
    let pixel_count = (width * height) as usize;
    let mut bgr = Vec::with_capacity(pixel_count * 3);
    for chunk in bgra.as_chunks::<4>().0.iter().take(pixel_count) {
        bgr.push(chunk[0]); // B
        bgr.push(chunk[1]); // G
        bgr.push(chunk[2]); // R
    }
    bgr
}

#[derive(Debug, serde::Serialize)]
struct HelperOcrRequest<'a> {
    id: u64,
    width: u32,
    height: u32,
    lang: &'a str,
    min_score: f32,
}

#[derive(Debug, serde::Deserialize)]
pub struct HelperWordJson {
    pub text: String,
    pub score: Option<f32>,
    #[serde(rename = "box")]
    pub bbox: [[f32; 2]; 4],
}

#[derive(Debug, serde::Deserialize)]
struct HelperLineJson {
    text: String,
    #[serde(rename = "box")]
    bbox: [[f32; 2]; 4],
    score: f32,
    words: Option<Vec<HelperWordJson>>,
}

#[derive(Debug, serde::Deserialize)]
struct HelperResponseJson {
    id: Option<u64>,
    ok: bool,
    lines: Option<Vec<HelperLineJson>>,
    ms: Option<f64>,
    error: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
enum ResponseMatch {
    Stale,
    Current,
    Future,
}

fn classify_response_id(resp_id: Option<u64>, req_id: u64) -> ResponseMatch {
    match resp_id {
        Some(id) if id < req_id => ResponseMatch::Stale,
        Some(id) if id > req_id => ResponseMatch::Future,
        _ => ResponseMatch::Current,
    }
}

#[derive(Debug, serde::Deserialize)]
struct ReadyEventJson {
    event: Option<String>,
}

struct ProcessSession {
    _child: Child,
    stdin: ChildStdin,
    stdout_lines: Lines<BufReader<ChildStdout>>,
    _job: JobObjectGuard,
}

pub struct OcrHelperClient {
    session: tokio::sync::Mutex<Option<ProcessSession>>,
    config: Arc<Mutex<AppConfig>>,
    is_ready: Arc<AtomicBool>,
    is_available: Arc<AtomicBool>,
    is_initializing: Arc<AtomicBool>,
    has_warned: Arc<AtomicBool>,
    restart_attempted: Arc<AtomicBool>,
    next_id: AtomicU64,
}

impl OcrHelperClient {
    /// Warm up the helper for Auto/RapidOCR. WinRT can start it on demand.
    pub fn new(config: Arc<Mutex<AppConfig>>) -> Arc<Self> {
        let warm_up = config.lock().unwrap_or_else(|e| e.into_inner()).ocr_engine != OcrMode::WinRt;
        let client = Arc::new(Self {
            session: tokio::sync::Mutex::new(None),
            config,
            is_ready: Arc::new(AtomicBool::new(false)),
            is_available: Arc::new(AtomicBool::new(false)),
            is_initializing: Arc::new(AtomicBool::new(false)),
            has_warned: Arc::new(AtomicBool::new(false)),
            restart_attempted: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
        });

        if warm_up {
            let client_clone = client.clone();
            tokio::spawn(async move {
                client_clone.init_session().await;
            });
        }

        client
    }

    /// Checks if the helper is ready and available for OCR requests.
    pub fn is_ready(&self) -> bool {
        self.is_ready.load(Ordering::Relaxed) && self.is_available.load(Ordering::Relaxed)
    }

    /// A cancelled foreground request must not consume the one restart attempt.
    /// Completed failures retain the limit until a successful session resets it.
    async fn restart_session_with(&self, initialize: impl std::future::Future<Output = ()>) {
        if self.restart_attempted.swap(true, Ordering::SeqCst) {
            return;
        }
        struct RestartGuard<'a> {
            attempted: &'a AtomicBool,
            completed: bool,
        }
        impl Drop for RestartGuard<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    self.attempted.store(false, Ordering::SeqCst);
                }
            }
        }
        let mut guard = RestartGuard {
            attempted: &self.restart_attempted,
            completed: false,
        };
        info!("Attempting one restart of OCR helper process...");
        initialize.await;
        guard.completed = true;
    }

    async fn init_session(&self) {
        if self.is_initializing.swap(true, Ordering::SeqCst) {
            tracing::debug!(
                "OCR helper initialization already in progress, skipping duplicate init."
            );
            return;
        }

        struct InitGuard<'a>(&'a AtomicBool);
        impl<'a> Drop for InitGuard<'a> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let _guard = InitGuard(&self.is_initializing);
        self.is_ready.store(false, Ordering::SeqCst);
        self.is_available.store(false, Ordering::SeqCst);

        let (launch, ocr_lang) = {
            let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner());
            (
                crate::types::application_dirs()
                    .and_then(|(exe_dir, root)| helper_command(&exe_dir, &root, &cfg)),
                cfg.ocr_lang.clone(),
            )
        };
        let mut cmd = match launch {
            Ok(cmd) => cmd,
            Err(message) => {
                if !self.has_warned.swap(true, Ordering::Relaxed) {
                    warn!("OCR helper unavailable: {message}");
                }
                return;
            }
        };
        info!("Starting OCR helper: {:?}", cmd.as_std().get_program());

        // Model loading belongs to the 30-second initialization budget, not
        // the shorter per-frame recognition timeout. This applies to both the
        // standalone executable and the Python script.
        cmd.env("SCREEN_TRANSLATOR_OCR_LANG", ocr_lang);
        let job = match create_kill_on_close_job() {
            Ok(j) => j,
            Err(e) => {
                error!("Failed to create Job Object for OCR helper: {}", e);
                self.is_available.store(false, Ordering::SeqCst);
                return;
            }
        };
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if !self.has_warned.swap(true, Ordering::Relaxed) {
                    warn!("Failed to spawn OCR helper process: {}", e);
                }
                self.is_available.store(false, Ordering::SeqCst);
                return;
            }
        };

        // Bind process to Windows Job Object
        if let Some(raw_handle) = child.raw_handle() {
            let handle = HANDLE(raw_handle as *mut _);
            if let Err(e) = assign_process_to_job(&job, handle) {
                error!("Failed to assign OCR helper to Job Object: {}", e);
            } else {
                info!("OCR helper successfully bound to KILL_ON_JOB_CLOSE Job Object.");
            }
        }

        let stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                error!("Failed to open stdin for OCR helper");
                self.is_available.store(false, Ordering::SeqCst);
                return;
            }
        };

        let stdout = match child.stdout.take() {
            Some(s) => s,
            None => {
                error!("Failed to open stdout for OCR helper");
                self.is_available.store(false, Ordering::SeqCst);
                return;
            }
        };

        if let Some(stderr) = child.stderr.take() {
            let mut stderr_reader = BufReader::new(stderr).lines();
            tokio::spawn(async move {
                while let Ok(Some(line)) = stderr_reader.next_line().await {
                    let clean = strip_ansi_codes(&line);
                    if clean.contains("[ERROR]") {
                        tracing::error!("[ocr_helper] {}", clean);
                    } else if is_empty_detection_notice(&clean) {
                        // Empty masks/crops are normal during cursor validation.
                        // Keep them available for diagnostics without warning spam.
                        tracing::debug!("[ocr_helper] {}", clean);
                    } else if clean.contains("[WARNING]") || clean.contains("[WARN]") {
                        tracing::warn!("[ocr_helper] {}", clean);
                    } else {
                        tracing::info!("[ocr_helper] {}", clean);
                    }
                }
            });
        }

        let mut stdout_lines = BufReader::new(stdout).lines();

        // Wait for {"event": "ready"} with 30s timeout without blocking UI
        info!("Waiting for OCR helper ready event (up to 30s)...");
        let ready_res =
            tokio::time::timeout(Duration::from_secs(30), stdout_lines.next_line()).await;

        let ready = match ready_res {
            Ok(Ok(Some(line))) => {
                if let Ok(evt) = serde_json::from_str::<ReadyEventJson>(&line)
                    && evt.event.as_deref() == Some("ready")
                {
                    info!("OCR helper reported ready event: {}", line);
                    true
                } else {
                    warn!("Unexpected first line from OCR helper: {}", line);
                    false
                }
            }
            Ok(Ok(None)) => {
                warn!("OCR helper process stdout closed before ready event.");
                false
            }
            Ok(Err(e)) => {
                warn!("IO error waiting for OCR helper ready event: {}", e);
                false
            }
            Err(_) => {
                warn!("Timed out waiting 30s for OCR helper ready event.");
                false
            }
        };

        if ready {
            let mut sess_lock = self.session.lock().await;
            *sess_lock = Some(ProcessSession {
                _child: child,
                stdin,
                stdout_lines,
                _job: job,
            });
            // Publish readiness only after ownership has moved into the session.
            // Cancellation while awaiting the mutex cannot leave a phantom session.
            self.is_ready.store(true, Ordering::SeqCst);
            self.is_available.store(true, Ordering::SeqCst);
            self.has_warned.store(false, Ordering::SeqCst);
            self.restart_attempted.store(false, Ordering::SeqCst);
        }
    }

    /// Recognizes text in raw frame using the Python helper process.
    /// If the process is dead, times out, or fails: marks helper unavailable, attempts one restart,
    /// and returns an Err so the caller can fall back cleanly to WinRT.
    pub async fn recognize(
        &self,
        frame: &CapturedFrame,
        lang: &str,
    ) -> Result<Vec<OcrBlock>, String> {
        let (blocks, _) = self.recognize_with_raw(frame, lang).await?;
        Ok(blocks)
    }

    pub async fn recognize_with_raw(
        &self,
        frame: &CapturedFrame,
        lang: &str,
    ) -> Result<(Vec<OcrBlock>, String), String> {
        let (lines, raw_json) = self.recognize_raw_lines_with_raw(frame, lang).await?;
        let blocks = cluster_lines_into_blocks(
            lines,
            Some((
                &frame.bgra_bytes,
                frame.width,
                frame.height,
                frame.offset_x,
                frame.offset_y,
            )),
        );
        Ok((blocks, raw_json))
    }

    pub async fn recognize_raw_lines(
        &self,
        frame: &CapturedFrame,
        lang: &str,
    ) -> Result<Vec<RecognizedLine>, String> {
        let (lines, _) = self.recognize_raw_lines_with_raw(frame, lang).await?;
        Ok(lines)
    }

    pub async fn recognize_raw_lines_with_raw(
        &self,
        frame: &CapturedFrame,
        lang: &str,
    ) -> Result<(Vec<RecognizedLine>, String), String> {
        if frame.width == 0 || frame.height == 0 || frame.bgra_bytes.is_empty() {
            return Ok((Vec::new(), String::new()));
        }

        if !self.is_ready() {
            if self.is_initializing.load(Ordering::SeqCst) {
                // If initialization is currently in progress, wait briefly for it to complete
                for _ in 0..30 {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    if self.is_ready() {
                        break;
                    }
                }
            }

            if !self.is_ready() {
                // If unavailable and restart has not been attempted yet, attempt one restart
                self.restart_session_with(self.init_session()).await;

                if !self.is_ready() {
                    if !self.has_warned.swap(true, Ordering::Relaxed) {
                        warn!("OCR helper is currently unavailable. Falling back to WinRT.");
                    }
                    return Err("OCR helper is unavailable".to_string());
                }
            }
        }

        let (timeout_ms, min_score) = {
            let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner());
            (cfg.helper_timeout_ms.max(500), cfg.helper_min_score)
        };

        let req_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let req_header = HelperOcrRequest {
            id: req_id,
            width: frame.width,
            height: frame.height,
            lang,
            min_score,
        };

        let mut header_bytes = serde_json::to_vec(&req_header)
            .map_err(|e| format!("Failed to serialize OCR request: {}", e))?;
        header_bytes.push(b'\n');

        let raw_bgr = bgra_to_bgr(&frame.bgra_bytes, frame.width, frame.height);

        let mut session_guard = self.session.lock().await;
        let mut writing_session = match session_guard.take() {
            Some(s) => s,
            None => {
                self.is_available.store(false, Ordering::SeqCst);
                return Err("OCR helper session is None".to_string());
            }
        };
        // Cancellation drops the owned session, so a partial frame cannot poison the next request.
        self.is_available.store(false, Ordering::SeqCst);

        // Write request header + raw BGR bytes
        let write_res = tokio::time::timeout(Duration::from_millis(timeout_ms), async {
            writing_session.stdin.write_all(&header_bytes).await?;
            writing_session.stdin.write_all(&raw_bgr).await?;
            writing_session.stdin.flush().await?;
            tokio::io::Result::Ok(())
        })
        .await;

        match write_res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                error!("IO error writing to OCR helper: {}", e);
                self.handle_failure("IO error writing to stdin", session_guard);
                return Err(format!("IO error writing to OCR helper: {}", e));
            }
            Err(_) => {
                error!("Timed out writing to OCR helper after {} ms", timeout_ms);
                self.handle_failure("write timed out", session_guard);
                return Err(format!(
                    "OCR helper write timed out after {} ms",
                    timeout_ms
                ));
            }
        }

        *session_guard = Some(writing_session);
        self.is_available.store(true, Ordering::SeqCst);
        let session = session_guard
            .as_mut()
            .expect("completed write restores the session");

        // Read JSON response in a loop, skipping any stale responses from cancelled previous requests
        let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
        let (resp, response_line) = loop {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                self.handle_failure("request timed out", session_guard);
                return Err(format!(
                    "OCR helper request #{} timed out after {} ms",
                    req_id, timeout_ms
                ));
            }

            let read_res = tokio::time::timeout(remaining, session.stdout_lines.next_line()).await;

            let response_line = match read_res {
                Ok(Ok(Some(line))) => line,
                Ok(Ok(None)) => {
                    self.handle_failure("stdout closed unexpectedly", session_guard);
                    return Err("OCR helper closed stdout unexpectedly".to_string());
                }
                Ok(Err(e)) => {
                    self.handle_failure("IO error reading stdout", session_guard);
                    return Err(format!("IO error reading from OCR helper: {}", e));
                }
                Err(_) => {
                    self.handle_failure("request timed out", session_guard);
                    return Err(format!(
                        "OCR helper request #{} timed out after {} ms",
                        req_id, timeout_ms
                    ));
                }
            };

            let parsed: HelperResponseJson = match serde_json::from_str(&response_line) {
                Ok(r) => r,
                Err(e) => {
                    self.handle_failure("desync / bad response", session_guard);
                    return Err(format!("Failed to parse OCR helper response: {}", e));
                }
            };

            match classify_response_id(parsed.id, req_id) {
                ResponseMatch::Stale => {
                    tracing::debug!(
                        "Skipping stale OCR helper response: expected req_id {}, got {:?}",
                        req_id,
                        parsed.id
                    );
                    continue;
                }
                ResponseMatch::Current => break (parsed, response_line),
                ResponseMatch::Future => {
                    self.handle_failure("desync / bad response", session_guard);
                    return Err(format!(
                        "OCR helper response ID mismatch: expected {}, got {:?}",
                        req_id, parsed.id
                    ));
                }
            }
        };

        if !resp.ok {
            let err_msg = resp
                .error
                .unwrap_or_else(|| "Unknown helper error".to_string());
            return Err(format!("OCR helper reported error: {}", err_msg));
        }

        self.restart_attempted.store(false, Ordering::SeqCst);

        let raw_lines = resp.lines.unwrap_or_default();
        if let Some(ms) = resp.ms {
            info!(
                "OCR helper recognized {} lines in {:.1} ms",
                raw_lines.len(),
                ms
            );
        }

        // Convert helper lines into RecognizedLine in desktop screen space
        let mut recognized = Vec::with_capacity(raw_lines.len());
        for line in raw_lines {
            if line.score < min_score {
                continue;
            }

            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            let mut min_y = f32::MAX;
            let mut max_y = f32::MIN;
            for pt in &line.bbox {
                min_x = min_x.min(pt[0]);
                max_x = max_x.max(pt[0]);
                min_y = min_y.min(pt[1]);
                max_y = max_y.max(pt[1]);
            }

            let local_x = min_x.round() as i32;
            let local_y = min_y.round() as i32;
            let w = (max_x - min_x).round().max(1.0) as i32;
            let h = (max_y - min_y).round().max(1.0) as i32;

            let rect = ScreenRect::new(local_x + frame.offset_x, local_y + frame.offset_y, w, h);

            let trimmed = line.text.trim();
            if trimmed.is_empty() {
                continue;
            }

            let words = if let Some(h_words) = line.words
                && !h_words.is_empty()
            {
                h_words
                    .into_iter()
                    .filter_map(|w| recognized_helper_word(w, frame.offset_x, frame.offset_y))
                    .collect()
            } else {
                split_line_words_proportionate(trimmed, rect)
            };

            recognized.push(RecognizedLine {
                confidence: Some(line.score),
                text: trimmed.to_string(),
                rect,
                words,
            });
        }

        Ok((recognized, response_line))
    }

    fn handle_failure(
        &self,
        reason: &str,
        mut session_guard: tokio::sync::MutexGuard<'_, Option<ProcessSession>>,
    ) {
        if !self.has_warned.swap(true, Ordering::Relaxed) {
            warn!(
                "OCR helper process failure ({}). Marking unavailable.",
                reason
            );
        }
        self.is_available.store(false, Ordering::SeqCst);
        self.is_ready.store(false, Ordering::SeqCst);
        *session_guard = None;
    }
}

fn recognized_helper_word(
    w: HelperWordJson,
    offset_x: i32,
    offset_y: i32,
) -> Option<RecognizedWord> {
    let w_text = w.text.trim();
    if w_text.is_empty() || w.bbox.iter().flatten().any(|value| !value.is_finite()) {
        return None;
    }
    let mut min_x = f32::MAX;
    let mut max_x = f32::MIN;
    let mut min_y = f32::MAX;
    let mut max_y = f32::MIN;
    for pt in &w.bbox {
        min_x = min_x.min(pt[0]);
        max_x = max_x.max(pt[0]);
        min_y = min_y.min(pt[1]);
        max_y = max_y.max(pt[1]);
    }
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    let local_x = min_x.round() as i32;
    let local_y = min_y.round() as i32;
    let w_w = (max_x - min_x).round().max(1.0) as i32;
    let w_h = (max_y - min_y).round().max(1.0) as i32;
    let rect = ScreenRect::new(
        local_x.checked_add(offset_x)?,
        local_y.checked_add(offset_y)?,
        w_w,
        w_h,
    );
    Some(RecognizedWord {
        confidence: w.score,
        is_estimated: false,
        text: w_text.to_string(),
        rect,
    })
}

/// Helper: returns proportional character weight for horizontal box partitioning.
fn char_weight(c: char) -> f32 {
    if c.is_whitespace() {
        0.5
    } else {
        match c {
            'i' | 'l' | 'I' | 'j' | 't' | 'f' | 'r' | '!' | '.' | ',' | '\'' | ':' | ';' | '|'
            | '1' => 0.55,
            'm' | 'w' | 'M' | 'W' => 1.4,
            _ => 1.0,
        }
    }
}

/// Splits recognized line text into words and estimates proportional horizontal bounding boxes
/// across the line rectangle based on character positions and lengths.
pub fn split_line_words_proportionate(text: &str, line_rect: ScreenRect) -> Vec<RecognizedWord> {
    let total_weight = text.chars().map(char_weight).sum::<f32>();
    if total_weight <= 0.0 || line_rect.width <= 0 {
        return Vec::new();
    }

    let mut words = Vec::new();
    let mut cum_weight = 0.0f32;
    let mut char_cursor = 0usize;

    for w_str in text.split_whitespace() {
        if let Some(pos) = text
            .chars()
            .skip(char_cursor)
            .position(|c| !c.is_whitespace())
        {
            for c in text.chars().skip(char_cursor).take(pos) {
                cum_weight += char_weight(c);
            }
            char_cursor += pos;
        }

        let w_weight: f32 = w_str.chars().map(char_weight).sum();
        let word_x =
            line_rect.x + ((cum_weight / total_weight) * line_rect.width as f32).round() as i32;
        let word_w = ((w_weight / total_weight) * line_rect.width as f32)
            .round()
            .max(1.0) as i32;

        words.push(RecognizedWord {
            confidence: None,
            is_estimated: true,
            text: w_str.to_string(),
            rect: ScreenRect::new(word_x, line_rect.y, word_w, line_rect.height),
        });

        cum_weight += w_weight;
        char_cursor += w_str.chars().count();
    }

    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_detection_is_a_diagnostic_notice_and_other_warnings_stay_visible() {
        assert!(is_empty_detection_notice(
            "[WARNING] main.py:164: The text detection result is empty"
        ));
        assert!(!is_empty_detection_notice(
            "[WARNING] Failed to load OCR model"
        ));
        assert!(!is_empty_detection_notice(
            "[ERROR] The text detection result is empty"
        ));
        assert!(!is_empty_detection_notice(
            "[WARNING] The text detection result is empty because a model failed"
        ));
    }

    #[test]
    fn helper_word_confidence_and_detected_geometry_survive_conversion() {
        for score in [Some(0.01), Some(0.99), None] {
            let word = recognized_helper_word(
                HelperWordJson {
                    text: " target ".to_string(),
                    score,
                    bbox: [[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],
                },
                -300,
                500,
            )
            .unwrap();
            assert_eq!(word.confidence, score);
            assert!(!word.is_estimated);
            assert_eq!(word.text, "target");
            assert_eq!(word.rect, ScreenRect::new(-290, 520, 50, 20));
        }
        let guessed = split_line_words_proportionate("Hello world", ScreenRect::new(0, 0, 100, 20));
        assert!(
            guessed
                .iter()
                .all(|word| word.is_estimated && word.confidence.is_none())
        );
    }

    #[test]
    fn helper_does_not_turn_invalid_boxes_into_detected_one_pixel_words() {
        for bbox in [
            [[10.0, 20.0]; 4],
            [[f32::NAN, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],
            [
                [10.0, f32::INFINITY],
                [60.0, 20.0],
                [60.0, 40.0],
                [10.0, 40.0],
            ],
        ] {
            assert!(
                recognized_helper_word(
                    HelperWordJson {
                        text: "word".to_string(),
                        score: Some(0.99),
                        bbox,
                    },
                    0,
                    0
                )
                .is_none()
            );
        }
    }

    #[test]
    fn test_split_line_words_proportionate() {
        let line = "The quick fox";
        let line_rect = ScreenRect::new(100, 50, 130, 20);
        let words = split_line_words_proportionate(line, line_rect);

        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "The");
        assert_eq!(words[1].text, "quick");
        assert_eq!(words[2].text, "fox");

        // The first word starts at line_rect.x
        assert_eq!(words[0].rect.x, 100);
        assert_eq!(words[0].rect.y, 50);
        assert_eq!(words[0].rect.height, 20);

        // Subsequent words must strictly advance to the right
        assert!(words[1].rect.x > words[0].rect.x);
        assert!(words[2].rect.x > words[1].rect.x);

        // Combined words must fit inside the line rect
        let last_word_end = words[2].rect.x + words[2].rect.width;
        assert!(last_word_end <= line_rect.x + line_rect.width + 1);
    }

    #[test]
    fn test_split_line_words_proportionate_weighted_rules() {
        // Тест 1: «ILL WOW» — вторая половина (тяжелые буквы W, O, W) должна быть шире первой (легкие I, L, L)
        let line = "ILL WOW";
        let line_rect = ScreenRect::new(0, 0, 100, 20);
        let words = split_line_words_proportionate(line, line_rect);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "ILL");
        assert_eq!(words[1].text, "WOW");
        assert!(
            words[1].rect.width > words[0].rect.width,
            "Вторая половина (WOW) должна быть шире первой (ILL): {} vs {}",
            words[1].rect.width,
            words[0].rect.width
        );

        // Тест 2: строка из одного слова
        let single_word = "Hello";
        let single_words = split_line_words_proportionate(single_word, line_rect);
        assert_eq!(single_words.len(), 1);
        assert_eq!(single_words[0].text, "Hello");
        assert_eq!(single_words[0].rect.x, line_rect.x);
        assert_eq!(single_words[0].rect.width, line_rect.width);

        // Тест 3: пустая строка
        let empty_words = split_line_words_proportionate("", line_rect);
        assert!(empty_words.is_empty());
    }

    #[test]
    fn test_bgra_to_bgr_conversion() {
        // Pixel 0: B=10, G=20, R=30, A=255 -> BGR should be [10, 20, 30]
        // Pixel 1: B=50, G=60, R=70, A=255 -> BGR should be [50, 60, 70]
        let bgra = vec![10, 20, 30, 255, 50, 60, 70, 255];
        let bgr = bgra_to_bgr(&bgra, 2, 1);
        assert_eq!(bgr, vec![10, 20, 30, 50, 60, 70]);
    }

    #[test]
    fn test_helper_line_bbox_to_screen_rect() {
        let bbox = [[10.0, 20.0], [100.0, 20.0], [100.0, 50.0], [10.0, 50.0]];
        let mut min_x = f32::MAX;
        let mut max_x = f32::MIN;
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        for pt in &bbox {
            min_x = min_x.min(pt[0]);
            max_x = max_x.max(pt[0]);
            min_y = min_y.min(pt[1]);
            max_y = max_y.max(pt[1]);
        }
        let offset_x = 500;
        let offset_y = 300;
        let rect = ScreenRect::new(
            min_x.round() as i32 + offset_x,
            min_y.round() as i32 + offset_y,
            (max_x - min_x).round() as i32,
            (max_y - min_y).round() as i32,
        );
        assert_eq!(rect.x, 510);
        assert_eq!(rect.y, 320);
        assert_eq!(rect.width, 90);
        assert_eq!(rect.height, 30);
    }

    #[test]
    fn test_kill_on_close_job_object_creation() {
        let job = create_kill_on_close_job();
        assert!(job.is_ok(), "Job Object creation must succeed on Windows");
        let guard = job.unwrap();
        assert!(!guard.0.is_invalid());
    }

    #[test]
    fn helper_interpreter_rejects_paths_depending_on_working_directory() {
        let (_, root) = crate::types::application_dirs().unwrap();
        for path in [r"..\python.exe", r"C:python.exe", r"\python.exe"] {
            assert!(interpreter_path(&root, Path::new(path)).is_err());
        }
        let script = root.join("ocr_helper/server.py");
        assert_eq!(
            interpreter_path(&root, Path::new("ocr_helper/server.py")).unwrap(),
            script
        );
    }

    #[test]
    fn helper_command_honors_installation_and_explicit_overrides() {
        let root = std::env::temp_dir().join(format!(
            "ocr-helper-paths-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let install = root.join("install");
        let dev_exe_dir = install.join("target/release");
        std::fs::create_dir_all(&dev_exe_dir).unwrap();
        std::fs::create_dir(install.join("dist")).unwrap();
        std::fs::create_dir(install.join("ocr_helper")).unwrap();
        let parent_exe = root.join("ocr_helper.exe");
        let dev_exe = install.join("dist/ocr_helper.exe");
        let bundled = install.join("ocr_helper.exe");
        let adjacent = dev_exe_dir.join("ocr_helper.exe");
        let script = install.join("ocr_helper/server.py");
        let python = root.join("python.exe");
        for path in [&parent_exe, &dev_exe, &script, &python] {
            std::fs::write(path, b"").unwrap();
        }

        let mut cfg = AppConfig::default();
        assert!(helper_command(&install, &install, &cfg).is_err());
        let program = |cmd: Command| PathBuf::from(cmd.as_std().get_program());
        assert_eq!(
            program(helper_command(&dev_exe_dir, &install, &cfg).unwrap()),
            dev_exe
        );
        std::fs::write(&bundled, b"").unwrap();
        std::fs::write(&adjacent, b"").unwrap();
        assert_eq!(
            program(helper_command(&install, &install, &cfg).unwrap()),
            bundled
        );
        assert_eq!(
            program(helper_command(&dev_exe_dir, &install, &cfg).unwrap()),
            adjacent
        );

        cfg.python_path = python.to_str().unwrap().to_owned();
        let cmd = helper_command(&install, &install, &cfg).unwrap();
        assert_eq!(
            cmd.as_std().get_args().collect::<Vec<_>>(),
            vec![script.as_os_str()]
        );
        assert_eq!(program(cmd), python);
        cfg.helper_path = Some(parent_exe.to_str().unwrap().to_owned());
        assert_eq!(
            program(helper_command(&install, &install, &cfg).unwrap()),
            parent_exe
        );
        for path in [
            "ocr_helper.exe".to_owned(),
            root.join("missing.exe").to_str().unwrap().to_owned(),
        ] {
            cfg.helper_path = Some(path);
            assert!(helper_command(&install, &install, &cfg).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn native_mode_does_not_launch_helper_on_startup() {
        // No Tokio runtime here: spawning a warm-up would panic.
        let cfg = AppConfig {
            ocr_engine: OcrMode::WinRt,
            ..AppConfig::default()
        };
        let helper = OcrHelperClient::new(Arc::new(Mutex::new(cfg)));
        assert!(!helper.is_ready());
        assert!(!helper.is_initializing.load(Ordering::SeqCst));
    }

    #[test]
    fn test_strip_ansi_codes() {
        // Colors
        let raw = "\x1b[32m[INFO] Hello World\x1b[0m";
        assert_eq!(strip_ansi_codes(raw), "[INFO] Hello World");

        let multi_color = "\x1b[1;31;42mColor Text\x1b[0m";
        assert_eq!(strip_ansi_codes(multi_color), "Color Text");

        // Cursor movements
        let cursor = "\x1b[2J\x1b[HHome \x1b[10;20HMove \x1b[2KClear \x1b[1AUp";
        assert_eq!(strip_ansi_codes(cursor), "Home Move Clear Up");

        // OSC window title with BEL and ST
        let osc_bel = "\x1b]0;Terminal Window Title\x07Visible Content";
        assert_eq!(strip_ansi_codes(osc_bel), "Visible Content");

        let osc_st = "\x1b]2;Another Window Title\x1b\\Visible ST Content";
        assert_eq!(strip_ansi_codes(osc_st), "Visible ST Content");

        // Two-character escape sequences
        let two_char = "\x1bMReverse \x1b7Save \x1b8Restore";
        assert_eq!(strip_ansi_codes(two_char), "Reverse Save Restore");

        // Truncated escape sequence at end of string (must not panic)
        let truncated1 = "Hello World\x1b";
        assert_eq!(strip_ansi_codes(truncated1), "Hello World");

        let truncated2 = "Hello World\x1b[";
        assert_eq!(strip_ansi_codes(truncated2), "Hello World");

        let truncated3 = "Hello World\x1b[31";
        assert_eq!(strip_ansi_codes(truncated3), "Hello World");

        let truncated4 = "Hello World\x1b]0;unfinished";
        assert_eq!(strip_ansi_codes(truncated4), "Hello World");

        // Plain string without ESC (unmodified)
        let plain = "Simple plain text 123! Привет мир";
        assert_eq!(strip_ansi_codes(plain), plain);
    }

    #[tokio::test]
    async fn test_handle_failure_marks_session_broken() {
        let config = Arc::new(Mutex::new(AppConfig::default()));
        let client = Arc::new(OcrHelperClient {
            session: tokio::sync::Mutex::new(None),
            config,
            is_ready: Arc::new(AtomicBool::new(true)),
            is_available: Arc::new(AtomicBool::new(true)),
            is_initializing: Arc::new(AtomicBool::new(false)),
            has_warned: Arc::new(AtomicBool::new(false)),
            restart_attempted: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
        });

        assert!(client.is_ready());

        let guard = client.session.lock().await;
        client.handle_failure("test failure", guard);

        assert!(!client.is_ready());
        assert!(!client.is_available.load(Ordering::SeqCst));
        assert!(!client.is_ready.load(Ordering::SeqCst));
        assert!(client.session.lock().await.is_none());
    }

    #[tokio::test]
    async fn test_init_session_concurrency_guard() {
        let config = Arc::new(Mutex::new(AppConfig::default()));
        let client = Arc::new(OcrHelperClient {
            session: tokio::sync::Mutex::new(None),
            config,
            is_ready: Arc::new(AtomicBool::new(false)),
            is_available: Arc::new(AtomicBool::new(false)),
            is_initializing: Arc::new(AtomicBool::new(true)),
            has_warned: Arc::new(AtomicBool::new(false)),
            restart_attempted: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
        });

        // While is_initializing is true, init_session should return immediately without spawning
        client.init_session().await;
        assert!(client.is_initializing.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_cancelled_restart_allows_next_request_to_initialize() {
        let client = Arc::new(OcrHelperClient {
            session: tokio::sync::Mutex::new(None),
            config: Arc::new(Mutex::new(AppConfig::default())),
            is_ready: Arc::new(AtomicBool::new(false)),
            is_available: Arc::new(AtomicBool::new(false)),
            is_initializing: Arc::new(AtomicBool::new(false)),
            has_warned: Arc::new(AtomicBool::new(false)),
            restart_attempted: Arc::new(AtomicBool::new(false)),
            next_id: AtomicU64::new(1),
        });
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let pending_client = client.clone();
        let pending = tokio::spawn(async move {
            pending_client
                .restart_session_with(async {
                    started_tx.send(()).unwrap();
                    std::future::pending::<()>().await;
                })
                .await;
        });
        started_rx.await.unwrap();
        assert!(client.restart_attempted.load(Ordering::SeqCst));
        pending.abort();
        assert!(pending.await.unwrap_err().is_cancelled());
        assert!(!client.restart_attempted.load(Ordering::SeqCst));

        let mut attempts = 0;
        client
            .restart_session_with(async {
                attempts += 1;
            })
            .await;
        assert_eq!(attempts, 1, "The next request must enter initialization");
        // An actual completed failure keeps the existing one-attempt limit.
        client
            .restart_session_with(async {
                attempts += 1;
            })
            .await;
        assert_eq!(attempts, 1);
    }

    #[test]
    fn test_helper_line_words_exact_boxes_deserialization() {
        let json_str = r#"{
            "id": 1,
            "ok": true,
            "lines": [
                {
                    "text": "PLEASE FOLLOW",
                    "box": [[90.0, 95.0], [300.0, 95.0], [300.0, 130.0], [90.0, 130.0]],
                    "score": 0.99,
                    "words": [
                        {"text": "PLEASE", "score": 1.0, "box": [[94.0, 97.0], [188.0, 97.0], [188.0, 128.0], [94.0, 128.0]]},
                        {"text": "FOLLOW", "score": 0.99, "box": [[198.0, 97.0], [292.0, 97.0], [292.0, 128.0], [198.0, 128.0]]}
                    ]
                }
            ]
        }"#;
        let resp: HelperResponseJson = serde_json::from_str(json_str).unwrap();
        assert!(resp.ok);
        let lines = resp.lines.unwrap();
        assert_eq!(lines.len(), 1);
        let words = lines[0].words.as_ref().unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "PLEASE");
        assert_eq!(words[1].text, "FOLLOW");
    }

    #[test]
    fn test_classify_response_id() {
        assert_eq!(classify_response_id(Some(5), 10), ResponseMatch::Stale);
        assert_eq!(classify_response_id(Some(10), 10), ResponseMatch::Current);
        assert_eq!(classify_response_id(None, 10), ResponseMatch::Current);
        assert_eq!(classify_response_id(Some(15), 10), ResponseMatch::Future);
    }

    #[tokio::test]
    async fn test_manga_fixtures_rapidocr_integration() {
        let mut config = AppConfig::default();
        let (_, root) = crate::types::application_dirs().unwrap();
        if interpreter_path(&root, Path::new(&config.python_path)).is_err() {
            let output = Command::new("python")
                .args(["-X", "utf8", "-c", "import sys; print(sys.executable)"])
                .creation_flags(CREATE_NO_WINDOW)
                .output()
                .await
                .expect("Install the OCR helper environment or put Python on PATH");
            assert!(
                output.status.success(),
                "Could not resolve the Python interpreter"
            );
            config.python_path = String::from_utf8(output.stdout)
                .expect("Python interpreter path must be UTF-8")
                .trim()
                .to_string();
        }
        config.helper_timeout_ms = 15000;
        config.helper_min_score = 0.5;
        let config_arc = Arc::new(Mutex::new(config));
        let client = OcrHelperClient::new(config_arc);

        // Ensure helper session is initialized
        client.init_session().await;
        assert!(
            client.is_ready(),
            "RapidOCR helper must initialize for the integration test"
        );

        let load_frame = |rel_path: &str| -> CapturedFrame {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
            let img = image::open(&path)
                .expect("OCR fixture must load")
                .to_rgba8();
            let (width, height) = (img.width(), img.height());
            let mut bgra = Vec::with_capacity((width * height * 4) as usize);
            for pixel in img.pixels() {
                bgra.push(pixel[2]);
                bgra.push(pixel[1]);
                bgra.push(pixel[0]);
                bgra.push(pixel[3]);
            }
            CapturedFrame {
                bgra_bytes: bgra,
                width,
                height,
                offset_x: 0,
                offset_y: 0,
            }
        };

        // 1. Fixture: please_follow.png
        {
            let frame = load_frame("tests/fixtures/ocr/please_follow.png");
            let (blocks, _) = client
                .recognize_with_raw(&frame, "en")
                .await
                .expect("OCR must succeed");
            let full_text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                full_text.contains("PLEASE"),
                "Must contain PLEASE: {}",
                full_text
            );
            assert!(
                full_text.contains("FOLLOW"),
                "Must contain FOLLOW: {}",
                full_text
            );
            assert!(
                full_text.contains("INSTRUCTIONS"),
                "Must contain INSTRUCTIONS: {}",
                full_text
            );
            assert!(
                !full_text.contains("4EASE"),
                "Must NOT contain 4EASE artifact: {}",
                full_text
            );
        }

        // 2. Fixture: utube_shorts.png
        {
            let frame = load_frame("tests/fixtures/ocr/utube_shorts.png");
            let (blocks, _) = client
                .recognize_with_raw(&frame, "en")
                .await
                .expect("OCR must succeed");
            let full_text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(
                full_text.contains("LET'S") || full_text.contains("POST"),
                "Must contain LET'S/POST: {}",
                full_text
            );
            assert!(full_text.contains("ON"), "Must contain ON: {}", full_text);
            assert!(
                full_text.contains("UTUBE"),
                "Must contain UTUBE: {}",
                full_text
            );
            assert!(
                full_text.contains("SHORTS"),
                "Must contain SHORTS: {}",
                full_text
            );
            assert!(
                !full_text.contains("bN"),
                "Must NOT contain bN artifact: {}",
                full_text
            );
        }

        // 3. Fixture: new_era_white_glow.png
        {
            let frame = load_frame("tests/fixtures/ocr/new_era_white_glow.png");
            let (blocks, _) = client
                .recognize_with_raw(&frame, "en")
                .await
                .expect("OCR must succeed");
            let full_text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert!(full_text.contains("HAS"), "Must contain HAS: {}", full_text);
            assert!(
                full_text.contains("ENTERED"),
                "Must contain ENTERED: {}",
                full_text
            );
            assert!(
                full_text.contains("NEW ERA"),
                "Must contain NEW ERA: {}",
                full_text
            );
            assert!(
                !full_text.contains("•PA"),
                "Must NOT contain •PA artifact: {}",
                full_text
            );
        }

        // Font normalization must preserve real word boxes at fixed screenshot
        // coordinates, including desktop offsets on a secondary monitor.
        for (fixture, px, py) in [
            ("manga_condensed.png", 94, 65),
            ("manga_low_contrast.png", 170, 57),
        ] {
            let mut frame = load_frame(&format!("tests/fixtures/ocr/{fixture}"));
            frame.offset_x = -900;
            frame.offset_y = 200;
            let blocks = client
                .recognize(&frame, "en")
                .await
                .expect("lettering OCR must succeed");
            let text = blocks
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(text, "WAIT! WE HAVE TO GET OUT OF HERE!", "{fixture}");
            let target = crate::types::find_text_under_cursor(
                &blocks,
                px + frame.offset_x,
                py + frame.offset_y,
            )
            .expect("normalized lettering must remain under the original cursor position");
            assert_eq!(target.word_text.as_deref(), Some("HAVE"), "{fixture}");
            assert!(
                !target.word_is_estimated,
                "font normalization must keep detected geometry"
            );
            assert!(
                crate::types::find_text_under_cursor(
                    &blocks,
                    frame.offset_x + 10,
                    frame.offset_y + 10,
                )
                .is_none(),
                "background must not become a word: {fixture}"
            );
        }
    }

    #[tokio::test]
    async fn test_cancelled_partial_write_discards_session() {
        let client = OcrHelperClient::new(Arc::new(Mutex::new(AppConfig::default())));
        client.is_initializing.store(true, Ordering::SeqCst);
        let mut child = Command::new("python")
            .args(["-u", "-c", "import sys,time; sys.stdin.buffer.readline(); print('header',file=sys.stderr,flush=True); time.sleep(30)"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn().unwrap();
        let job = create_kill_on_close_job().unwrap();
        assign_process_to_job(&job, HANDLE(child.raw_handle().unwrap() as *mut _)).unwrap();
        let mut ack = BufReader::new(child.stderr.take().unwrap()).lines();
        let session = ProcessSession {
            stdin: child.stdin.take().unwrap(),
            stdout_lines: BufReader::new(child.stdout.take().unwrap()).lines(),
            _child: child,
            _job: job,
        };
        *client.session.lock().await = Some(session);
        client.is_ready.store(true, Ordering::SeqCst);
        client.is_available.store(true, Ordering::SeqCst);
        let requester = client.clone();
        let task = tokio::spawn(async move {
            let frame = CapturedFrame {
                bgra_bytes: vec![0; 1000 * 1000 * 4],
                width: 1000,
                height: 1000,
                offset_x: 0,
                offset_y: 0,
            };
            requester.recognize_raw_lines_with_raw(&frame, "en").await
        });
        let line = tokio::time::timeout(Duration::from_secs(5), ack.next_line())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(line.as_deref(), Some("header"));
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(client.session.lock().await.is_none());
        assert!(!client.is_ready());
    }
}

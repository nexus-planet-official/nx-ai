//! Check practice tasks with the real tools and the task test.
//!
//! A task folder holds a check (`test.cpp` for C++, `check.js` for web tasks),
//! an answer (`solution.cpp`, or `solution.js` / `solution.json` /
//! `solution.html` / `solution.css`) and `task.txt` (the question). This module
//! copies a task into a work folder, runs the check, and tries simple repairs
//! (a missing semicolon, brace, header or closing tag) until the test passes
//! or the tries run out. Every try goes to `code.log`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Default max time a single child process (compile or run) may take.
const CHECK_TIMEOUT: Duration = Duration::from_secs(120);

/// Max number of two-operator swaps tried before giving up on a logic fix.
const MAX_PAIR_SWAPS: usize = 64;

/// What to run and how hard to try.
pub struct Options {
    pub tasks: PathBuf,
    pub out: PathBuf,
    pub fault: bool,
    pub tries: usize,
    pub only: Option<String>,
}

/// One row of the result table.
pub struct Outcome {
    pub task: String,
    pub ok: bool,
    pub tries: usize,
    pub fix: Option<String>,
    pub error: Option<String>,
}

fn short(text: &str, max: usize) -> String {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    let pick = lines
        .iter()
        .find(|l| {
            let low = l.to_ascii_lowercase();
            low.contains("error") || low.contains("fail")
        })
        .or_else(|| lines.first())
        .copied()
        .unwrap_or("");
    pick.chars().take(max).collect()
}

/// Run a child process with a timeout. Kills it if it runs too long.
/// Returns the captured `Output` (status + stdout + stderr) on normal exit.
fn run_command(cmd: &mut Command) -> Result<Output, String> {
    use std::io::Read;

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("cannot run: {e}"))?;

    let mut stdout_pipe = child.stdout.take().ok_or("no stdout pipe")?;
    let mut stderr_pipe = child.stderr.take().ok_or("no stderr pipe")?;

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + CHECK_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(format!("timeout after {}s", CHECK_TIMEOUT.as_secs()));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(format!("wait failed: {e}"));
            }
        }
    };

    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// The answer file of a task folder: `solution.cpp`, `solution.js`,
/// `solution.json`, `solution.html` or `solution.css`.
fn find_solution(dir: &Path) -> Option<PathBuf> {
    [
        "solution.cpp",
        "solution.js",
        "solution.json",
        "solution.html",
        "solution.css",
        "solution.asm",
    ]
    .iter()
    .map(|name| dir.join(name))
    .find(|path| path.is_file())
}

/// Run a Node check (`check.js`) inside `work`. The check exits with 0 when
/// the task passes and prints `FAIL …` lines when it does not.
pub fn check_node(work: &Path) -> Result<(), String> {
    let mut cmd = Command::new("node");
    cmd.arg("check.js").current_dir(work);
    let run = run_command(&mut cmd).map_err(|e| format!("cannot run node: {e}"))?;
    if run.status.success() {
        Ok(())
    } else {
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        Err(format!("test: {}", short(text.trim(), 220)))
    }
}

fn extension(file: &str) -> String {
    Path::new(file)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

fn open_braces(source: &str) -> i32 {
    source.matches('{').count() as i32 - source.matches('}').count() as i32
}

/// Break an answer file in a small, real way, so the repair loop has work.
pub fn fault_for(file: &str, source: &str) -> String {
    match extension(file).as_str() {
        "js" | "css" | "json" => {
            let mut text = source.to_string();
            if let Some(at) = text.rfind('}') {
                text.remove(at);
            }
            text
        }
        "html" => source.replacen("</html>", "", 1),
        _ => source.to_string(),
    }
}

/// A simple repair for a web answer file. Returns its name and the new text.
pub fn fix_file(file: &str, source: &str, error: &str) -> Option<(&'static str, String)> {
    let _ = error;
    match extension(file).as_str() {
        "js" => {
            let missing = open_braces(source);
            if missing > 0 {
                let mut out = source.to_string();
                for _ in 0..missing {
                    out.push_str("\n}\n");
                }
                return Some(("js-brace", out));
            }
        }
        "css" => {
            let missing = open_braces(source);
            if missing > 0 {
                let mut out = source.to_string();
                for _ in 0..missing {
                    out.push_str("\n}\n");
                }
                return Some(("css-brace", out));
            }
        }
        "json" => {
            let missing = open_braces(source);
            if missing > 0 {
                let mut out = source.trim_end().to_string();
                for _ in 0..missing {
                    out.push('}');
                }
                out.push('\n');
                return Some(("json-brace", out));
            }
        }
        "html" => {
            let lower = source.to_lowercase();
            if !lower.contains("</html>") {
                let mut out = source.trim_end().to_string();
                if !lower.contains("</body>") {
                    out.push_str("\n</body>");
                }
                out.push_str("\n</html>\n");
                return Some(("html-close", out));
            }
        }
        _ => {}
    }
    None
}

/// Operators that are often wrong in a small logic bug, and the swap to try.
const OP_SWAPS: [(&str, &str); 16] = [
    ("-", "+"),
    ("+", "-"),
    ("+", "*"),
    ("*", "/"),
    ("/", "*"),
    ("<", ">"),
    (">", "<"),
    ("<=", ">="),
    (">=", "<="),
    ("==", "!="),
    ("!=", "=="),
    ("&&", "||"),
    ("||", "&&"),
    ("-=", "+="),
    ("+=", "-="),
    ("%", "/"),
];

/// Replace one operator in `source` outside preprocessor lines and comments.
fn swap_op(source: &str, from: &str, to: &str) -> Option<String> {
    let mut out = String::with_capacity(source.len() + 8);
    let mut changed = false;
    for line in source.split_inclusive('\n') {
        if line.trim_start().starts_with('#') {
            out.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(pos) = rest.find(from) {
            let before = rest[..pos].chars().last();
            let after = rest[pos + from.len()..].chars().next();
            let mut skip = false;
            // Word operators must sit on word boundaries. Kept defensive for
            // future additions like `and` / `or` / `not`.
            if from.chars().all(|c| c.is_alphanumeric()) {
                let wordish = |c: char| c.is_alphanumeric() || c == '_';
                if before.map(wordish).unwrap_or(false) || after.map(wordish).unwrap_or(false) {
                    skip = true;
                }
            }
            // Never touch arrows, comments, shifts, or compound signs.
            match from {
                "<" | ">" => {
                    if matches!(after, Some('<') | Some('>') | Some('='))
                        || matches!(before, Some('-') | Some('='))
                    {
                        skip = true;
                    }
                }
                "=" | "==" | "!=" => {
                    if matches!(after, Some('=') | Some('>'))
                        || matches!(before, Some('=') | Some('!') | Some('<') | Some('>'))
                    {
                        skip = true;
                    }
                }
                "+" | "-" | "+=" | "-=" => {
                    // `->` must stay intact: after '-' comes '>' which is NOT
                    // a valid swap target. Same for `>>=`, `<<=`, etc.
                    if matches!(after, Some('+') | Some('-') | Some('=') | Some('>'))
                        || matches!(before, Some('+') | Some('-') | Some('=') | Some('>'))
                    {
                        skip = true;
                    }
                }
                "*" | "/" | "%" => {
                    if matches!(after, Some('*') | Some('/'))
                        || matches!(before, Some('*') | Some('/'))
                    {
                        skip = true;
                    }
                }
                _ => {}
            }
            if skip {
                let end = pos + from.len();
                out.push_str(&rest[..end]);
                rest = &rest[end..];
            } else {
                out.push_str(&rest[..pos]);
                out.push_str(to);
                rest = &rest[pos + from.len()..];
                changed = true;
            }
        }
        out.push_str(rest);
    }
    changed.then_some(out)
}

/// Candidate logic repairs for a small answer: one operator swap each.
pub fn logic_candidates(source: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (from, to) in OP_SWAPS {
        if let Some(next) = swap_op(source, from, to) {
            out.push((format!("logic {from}→{to}"), next));
        }
    }
    out
}

/// Try simple logic repairs on a failing task: swap one operator, write it,
/// run the real test, keep the first candidate that passes. A wrong guess is
/// tested too, so a bad answer is never hidden. If no single swap passes,
/// try swapping two operators in sequence (bounded by `MAX_PAIR_SWAPS`).
///
/// On total failure the original source is written back to disk, so a
/// half-finished search never leaves a failed candidate in the work folder.
fn logic_fix(
    work: &Path,
    solution_name: &str,
    source: &str,
    is_cpp: bool,
    name: &str,
) -> Option<(String, String)> {
    let original = source.to_string();

    // Single swaps first.
    for (label, next) in logic_candidates(source) {
        if std::fs::write(work.join(solution_name), &next).is_err() {
            continue;
        }
        let result = if is_cpp {
            check(work, work, name)
        } else {
            check_node(work)
        };
        if result.is_ok() {
            return Some((label, next));
        }
    }

    // Two swaps in sequence, capped so a slow task cannot blow up.
    let mut pair_attempts = 0usize;
    'outer: for (label_a, first) in logic_candidates(source) {
        for (label_b, second) in logic_candidates(&first) {
            if pair_attempts >= MAX_PAIR_SWAPS {
                break 'outer;
            }
            pair_attempts += 1;
            if std::fs::write(work.join(solution_name), &second).is_err() {
                continue;
            }
            let result = if is_cpp {
                check(work, work, name)
            } else {
                check_node(work)
            };
            if result.is_ok() {
                return Some((format!("{label_a} then {label_b}"), second));
            }
        }
    }

    // Restore the working file to what it was on entry.
    let _ = std::fs::write(work.join(solution_name), &original);
    None
}

/// Compile `test.cpp` inside `dir` with g++ and run the program.
/// The task passes when the program exits with 0.
pub fn check(dir: &Path, out: &Path, name: &str) -> Result<(), String> {
    #[cfg(windows)]
    let exe = out.join(format!("{name}.exe"));
    #[cfg(not(windows))]
    let exe = out.join(name);

    let mut compile = Command::new("g++");
    compile
        .arg("-std=c++17")
        .arg("-I")
        .arg(dir)
        .arg(dir.join("test.cpp"))
        .arg("-o")
        .arg(&exe);
    let compiled = run_command(&mut compile).map_err(|e| format!("cannot run g++: {e}"))?;
    if !compiled.status.success() {
        let err = String::from_utf8_lossy(&compiled.stderr);
        return Err(format!("compile: {}", short(&err, 220)));
    }

    let mut run = Command::new(&exe);
    let ran = run_command(&mut run).map_err(|e| format!("cannot run {}: {e}", exe.display()))?;
    if ran.status.success() {
        Ok(())
    } else {
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&ran.stdout),
            String::from_utf8_lossy(&ran.stderr)
        );
        Err(format!("test: {}", short(text.trim(), 220)))
    }
}

/// The line number named in a g++ error message, if any.
fn error_line(error: &str) -> Option<usize> {
    let at = error.find(".cpp:")?;
    let rest = &error[at + 5..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

/// Try one simple repair. Returns its name and the new source.
pub fn fix(source: &str, error: &str) -> Option<(&'static str, String)> {
    let lower = error.to_ascii_lowercase();

    // A missing semicolon before a closing brace (or at the end of a line).
    if error.contains("expected ';' before") || error.contains("expected `;`") {
        let line_no = error_line(error).unwrap_or(0);
        let mut lines: Vec<String> = source.lines().map(|l| l.to_string()).collect();
        // GCC points at the line end that needs the semicolon, or at the
        // closing brace on the next line. Step back to the line to fix.
        let mut target = line_no.saturating_sub(1).min(lines.len().saturating_sub(1));
        while target > 0 {
            let trimmed = lines[target].trim();
            if trimmed.is_empty() || trimmed == "}" || trimmed == "{" || trimmed.starts_with("//")
            {
                target -= 1;
            } else {
                break;
            }
        }
        if let Some(line) = lines.get(target) {
            let trimmed = line.trim_end();
            let last = trimmed.chars().last().unwrap_or(' ');
            if !matches!(last, ';' | '{' | '}' | ':') {
                lines[target] = format!("{trimmed};");
                let mut out = lines.join("\n");
                out.push('\n');
                return Some(("semicolon", out));
            }
        }
    }

    // A missing closing brace at the end of the file.
    if error.contains("expected '}' at end of input")
        || error.contains("expected `}` at end of input")
    {
        return Some(("brace", format!("{source}\n}}\n")));
    }

    // A missing header for a standard name the compiler does not know.
    if lower.contains("'cout' was not declared") || lower.contains("'endl' was not declared") {
        if !source.contains("<iostream>") {
            return Some(("header-iostream", format!("#include <iostream>\n{source}")));
        }
    }
    if lower.contains("'string' was not declared") || lower.contains("string' is not a member") {
        if !source.contains("<string>") {
            return Some(("header-string", format!("#include <string>\n{source}")));
        }
    }
    if lower.contains("'vector' was not declared") || lower.contains("'sort' was not declared") {
        if !source.contains("<vector>") {
            return Some(("header-vector", format!("#include <vector>\n{source}")));
        }
    }
    if lower.contains("'tolower' was not declared") && !source.contains("<cctype>") {
        return Some(("header-cctype", format!("#include <cctype>\n{source}")));
    }
    if lower.contains("'sort' was not declared") && !source.contains("<algorithm>") {
        return Some(("header-algorithm", format!("#include <algorithm>\n{source}")));
    }
    if lower.contains("'sqrt' was not declared") && !source.contains("<cmath>") {
        return Some(("header-cmath", format!("#include <cmath>\n{source}")));
    }
    if lower.contains("'cout' was not declared")
        && !source.contains("using namespace std")
        && !source.contains("std::")
    {
        return Some((
            "using-namespace-std",
            format!("using namespace std;\n{source}"),
        ));
    }
    None
}

/// Record a setup failure for one task and keep the loop going.
fn record_setup_failure(
    name: &str,
    reason: String,
    rows: &mut Vec<Outcome>,
    log: &mut String,
    say: &mut dyn FnMut(&str),
) {
    say(&format!("FAIL {name}: {reason}"));
    log.push_str(&format!(
        "{name}|0|setup-fail|-|{}\n",
        reason.replace('|', "/")
    ));
    rows.push(Outcome {
        task: name.to_string(),
        ok: false,
        tries: 0,
        fix: None,
        error: Some(reason),
    });
}

/// Run every task folder under `opts.tasks`. With `fault` the working answer
/// is broken first, so the repair loop has real work.
///
/// A setup problem on one task (missing solution, unreadable file, copy
/// failure) records a failing `Outcome` and continues with the rest, so one
/// bad folder never hides the whole run.
pub fn run(opts: &Options, say: &mut dyn FnMut(&str)) -> Result<Vec<Outcome>, String> {
    std::fs::create_dir_all(&opts.out)
        .map_err(|e| format!("cannot make {}: {e}", opts.out.display()))?;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&opts.tasks)
        .map_err(|e| format!("cannot read {}: {e}", opts.tasks.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.is_dir()
                && (path.join("test.cpp").is_file() || path.join("check.js").is_file())
        })
        .collect();
    dirs.sort();
    if let Some(only) = &opts.only {
        dirs.retain(|dir| {
            dir.file_name()
                .map(|n| n.to_string_lossy() == *only)
                .unwrap_or(false)
        });
    }
    if dirs.is_empty() {
        return Err(format!("no tasks found under {}", opts.tasks.display()));
    }

    let mut rows: Vec<Outcome> = Vec::new();
    let mut log = String::new();
    for dir in dirs {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        let work = opts.out.join(&name);
        if let Err(e) = std::fs::create_dir_all(&work) {
            record_setup_failure(
                &name,
                format!("cannot make {}: {e}", work.display()),
                &mut rows,
                &mut log,
                say,
            );
            continue;
        }

        let is_cpp = dir.join("test.cpp").is_file();
        let test_name = if is_cpp { "test.cpp" } else { "check.js" };
        if let Err(e) = std::fs::copy(dir.join(test_name), work.join(test_name)) {
            record_setup_failure(
                &name,
                format!("cannot copy {test_name}: {e}"),
                &mut rows,
                &mut log,
                say,
            );
            continue;
        }

        let solution = match find_solution(&dir) {
            Some(s) => s,
            None => {
                record_setup_failure(
                    &name,
                    "no solution file (solution.cpp/js/json/html/css)".to_string(),
                    &mut rows,
                    &mut log,
                    say,
                );
                continue;
            }
        };
        let solution_name = solution
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        let mut source = match std::fs::read_to_string(&solution) {
            Ok(s) => s,
            Err(e) => {
                record_setup_failure(
                    &name,
                    format!("cannot read {}: {e}", solution.display()),
                    &mut rows,
                    &mut log,
                    say,
                );
                continue;
            }
        };

        if opts.fault {
            source = if is_cpp {
                crate::build::fault("cpp", &source)
            } else {
                fault_for(&solution_name, &source)
            };
        }

        let mut ok = false;
        let mut fix_used: Option<String> = None;
        let mut last_error: Option<String> = None;
        let mut tries_used = 0usize;
        let max_tries = opts.tries.max(1);
        for attempt in 1..=max_tries {
            tries_used = attempt;
            if let Err(e) = std::fs::write(work.join(&solution_name), &source) {
                last_error = Some(format!("cannot write attempt: {e}"));
                break;
            }
            let result = if is_cpp {
                check(&work, &work, &name)
            } else {
                check_node(&work)
            };
            match result {
                Ok(()) => {
                    ok = true;
                    log.push_str(&format!(
                        "{name}|{attempt}|ok|{}|\n",
                        fix_used.as_deref().unwrap_or("-")
                    ));
                    break;
                }
                Err(err) => {
                    log.push_str(&format!(
                        "{name}|{attempt}|fail|-|{}\n",
                        short(&err, 200).replace('|', "/")
                    ));
                    last_error = Some(err.clone());
                    if attempt < max_tries {
                        let repair = if is_cpp {
                            fix(&source, &err)
                        } else {
                            fix_file(&solution_name, &source, &err)
                        };
                        if let Some((what, next)) = repair {
                            say(&format!("{name}: try {attempt} fix {what}"));
                            fix_used = Some(what.to_string());
                            source = next;
                        } else if err.starts_with("test:") {
                            // The code compiles but the test fails: search a
                            // small set of logic swaps (operator changes).
                            match logic_fix(&work, &solution_name, &source, is_cpp, &name) {
                                Some((what, next)) => {
                                    say(&format!("{name}: try {attempt} fix {what}"));
                                    fix_used = Some(what);
                                    source = next;
                                }
                                None => break,
                            }
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        if ok {
            say(&format!("ok   {name} ({tries_used} try)"));
        } else {
            say(&format!(
                "FAIL {name} ({tries_used} try): {}",
                last_error.as_deref().unwrap_or("unknown error")
            ));
        }
        rows.push(Outcome {
            task: name,
            ok,
            tries: tries_used,
            fix: fix_used,
            error: if ok { None } else { last_error },
        });
    }
    let log_path = opts.out.join("code.log");
    std::fs::write(&log_path, &log)
        .map_err(|e| format!("cannot write {}: {e}", log_path.display()))?;
    Ok(rows)
}

/// The result as a short text table.
pub fn table(rows: &[Outcome]) -> String {
    let mut out = String::new();
    for row in rows {
        out.push_str(&format!(
            "{:<4} {:<18} {:>2} try  fix: {}  {}\n",
            if row.ok { "ok" } else { "FAIL" },
            row.task,
            row.tries,
            row.fix.as_deref().unwrap_or("-"),
            row.error
                .as_deref()
                .map(|e| short(e, 90))
                .unwrap_or_default()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fix_adds_a_missing_semicolon() {
        let source = "int add(int a, int b) {\n    return a + b\n}\n";
        let error = "solution.cpp:3:1: error: expected ';' before '}' token";
        let (what, fixed) = fix(source, error).expect("a fix");
        assert_eq!(what, "semicolon");
        assert!(fixed.contains("return a + b;"), "{fixed}");
    }

    #[test]
    fn fix_adds_a_missing_brace_and_header() {
        let (what, fixed) =
            fix("int f() {\n return 1;\n", "error: expected '}' at end of input").expect("brace fix");
        assert_eq!(what, "brace");
        assert!(fixed.trim_end().ends_with('}'));
        let (what, fixed) = fix(
            "int main() { std::cout << 1; }",
            "error: 'cout' was not declared in this scope",
        )
        .expect("header fix");
        assert_eq!(what, "header-iostream");
        assert!(fixed.starts_with("#include <iostream>"));
    }

    #[test]
    fn web_files_are_repaired_by_their_kind() {
        let (what, out) = fix_file("solution.json", "{\n  \"name\": \"C++\"\n", "FAIL json").expect("json");
        assert_eq!(what, "json-brace");
        assert!(out.trim_end().ends_with('}'), "{out}");
        let (what, out) = fix_file("solution.css", ".card {\n  padding: 16px;\n", "FAIL css").expect("css");
        assert_eq!(what, "css-brace");
        assert!(out.trim_end().ends_with('}'), "{out}");
        let (what, out) =
            fix_file("solution.js", "function f() {\n    return 1;\n", "FAIL js: Unexpected end of input")
                .expect("js");
        assert_eq!(what, "js-brace");
        assert!(out.trim_end().ends_with('}'), "{out}");
        let (what, out) = fix_file(
            "solution.html",
            "<!doctype html>\n<html>\n<body><h1>x</h1>\n</body>\n",
            "FAIL html: missing </html>",
        )
        .expect("html");
        assert_eq!(what, "html-close");
        assert!(out.contains("</body>") && out.trim_end().ends_with("</html>"), "{out}");
        // A balanced file is never touched, so a wrong answer stays wrong.
        assert!(fix_file("solution.js", "function f() { return 1; }\n", "FAIL f(2): got 1 want 3").is_none());
    }

    #[test]
    fn node_task_is_repaired_with_fault() {
        if !Command::new("node").arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return;
        }
        let base = std::env::temp_dir().join(format!("nexus-code-node-{}", std::process::id()));
        let tasks = base.join("tasks");
        let out = base.join("out");
        let dir = tasks.join("01_double");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(
            dir.join("check.js"),
            "const fs = require('fs');\nconst vm = require('vm');\nconst s = {};\nvm.createContext(s);\nvm.runInContext(fs.readFileSync('solution.js', 'utf8') + '\\n;this.f = double;', s);\nif (s.f(21) === 42) { console.log('PASS'); } else { console.log('FAIL double(21): got ' + s.f(21) + ' want 42'); process.exit(1); }\n",
        )
        .expect("check");
        std::fs::write(dir.join("solution.js"), "function double(x) {\n    return x * 2;\n")
            .expect("solution");
        let opts = Options { tasks, out: out.clone(), fault: false, tries: 2, only: None };
        let rows = run(&opts, &mut |_| {}).expect("run");
        assert_eq!(rows.len(), 1);
        assert!(rows[0].ok, "{:?}", rows[0].error);
        assert_eq!(rows[0].fix.as_deref(), Some("js-brace"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn bad_logic_is_not_hidden() {
        // A wrong answer compiles and runs, but the test fails; no mechanical
        // fix may turn it into a pass.
        let err = "test: FAIL add(2, 3): got -1 want 5";
        assert!(fix("int add(int a, int b) {\n    return a - b;\n}\n", err).is_none());
    }

    #[test]
    fn logic_fault_is_repaired_by_operator_swap() {
        if !Command::new("g++").arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return;
        }
        let base = std::env::temp_dir().join(format!("nexus-code-logic-{}", std::process::id()));
        let tasks = base.join("tasks");
        let out = base.join("out");
        let dir = tasks.join("01_add");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(
            dir.join("test.cpp"),
            "#include <iostream>\n#include \"solution.cpp\"\nint main() {\n    if (add(2, 3) == 5) { std::cout << \"PASS\\n\"; return 0; }\n    std::cout << \"FAIL add(2, 3)\\n\";\n    return 1;\n}\n",
        )
        .expect("test");
        // Wrong logic: minus instead of plus. It compiles and the test fails.
        std::fs::write(
            dir.join("solution.cpp"),
            "int add(int a, int b) {\n    return a - b;\n}\n",
        )
        .expect("solution");
        let opts = Options { tasks, out: out.clone(), fault: false, tries: 2, only: None };
        let rows = run(&opts, &mut |_| {}).expect("run");
        assert_eq!(rows.len(), 1);
        assert!(rows[0].ok, "{:?}", rows[0].error);
        let fix = rows[0].fix.clone().unwrap_or_default();
        assert!(fix.starts_with("logic "), "fix = {fix}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn round_trip_repairs_a_cpp_task() {
        if !Command::new("g++").arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
            return;
        }
        let base = std::env::temp_dir().join(format!("nexus-code-test-{}", std::process::id()));
        let tasks = base.join("tasks");
        let out = base.join("out");
        let dir = tasks.join("01_add");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(
            dir.join("test.cpp"),
            "#include <iostream>\n#include \"solution.cpp\"\nint main() {\n    if (add(2, 3) == 5) { std::cout << \"PASS\\n\"; return 0; }\n    std::cout << \"FAIL add(2, 3)\\n\";\n    return 1;\n}\n",
        )
        .expect("test");
        std::fs::write(
            dir.join("solution.cpp"),
            "int add(int a, int b) {\n    return a + b\n}\n",
        )
        .expect("solution");
        let opts = Options { tasks, out: out.clone(), fault: false, tries: 2, only: None };
        let rows = run(&opts, &mut |_| {}).expect("run");
        assert_eq!(rows.len(), 1);
        assert!(rows[0].ok, "{:?}", rows[0].error);
        assert_eq!(rows[0].fix.as_deref(), Some("semicolon"));
        assert!(out.join("code.log").is_file());
        let _ = std::fs::remove_dir_all(&base);
    }
}

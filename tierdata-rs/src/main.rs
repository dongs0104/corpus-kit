//! tierdata-rs: Rust port of tierdata L1 (Python tierdata.l1/ops) + cross-source dedup
//!
//!   tierdata-rs l1 --src <dir|glob> --out-dir <dataset dir> --config <c> --lang ko|en
//!       [--text-col text] [--threads N] [--limit-files N] [--limit-rows N]
//!       [--rg-per-task K] [--max-tasks M] [--shard i/N] [--slots S] [--stale-sec 600] [--heartbeat-sec 30]
//!       [--poll-sec 30] [--no-wait] [--chunk-rows 65536]
//!   tierdata-rs merge-stats --out-dir <dataset dir> --config <c>
//!   tierdata-rs tasks --src ... --out-dir ... --config ... [--rg-per-task K]   (list tasks and their status)
//!
//!   tierdata-rs export --pairs PAIRS.jsonl --out DIR [--split-by source|domain] [--batch 64] [--zstd 3]
//!   tierdata-rs export (--pool DIR --decisions RUN/out/pool | --input GLOB) --out DIR
//!       [--batch 64] [--threads 16] [--slots N] [--zstd 3] [--background]
//!       [--decontam-index DIR] [--df-artifact df.json] [--seq-guard tag|drop|off] [--drop-ids FILE...]
//!   tierdata-rs decontam build --input PARQUET_OR_DIR --eval TEXT_PARQUET_OR_JSONL --index DIR [--source-col NAME] [--source-map TSV]
//!       [--work DIR [--slots 4] [--stale-sec 600] [--heartbeat-sec 30] [--poll-sec 5]]   (cooperative build: run the same
//!       command on any number of hosts that share DIR; identical output to a one-process build)
//!   tierdata-rs decontam scan --index DIR --out DIR [--threads 16] [--slots 8] [--no-wait] [--row-col NAME]
//!       (build and scan: [--background] = SCHED_IDLE, nice 19, idle I/O: only CPU other work leaves free)
//!
//!   tierdata-rs dedup <plan|all|STAGE|status|locate> --run <dir> [--threads 48] [--slots S]
//!       (map default slots: enough tasks for two row groups per thread, at least 4, at most one per 2 GiB)
//!       STAGE: map bucket need gather verify cluster simgather sim simmerge write summary (all = plan if missing, then every stage)
//!       plan: --sources name=glob,name:textcol=glob,... (earlier = higher priority) [--text-col text] [--limit-rows N (per source)]
//!             [--partitions 256] [--rg-per-task K] [--files-per-task F (one map task = up to F consecutive whole files of a
//!              source; for inputs of many small files, since every partition reads every map output)] [--min-sim 0.7] [--sig-bits 32|16|8] [--out-dir D (default <run>/out)]
//!             [--map-from RUN (reuse the map stage of RUN: same inputs, its stored signature bits >= --sig-bits)]
//!             [--profile marin|v6] [--decontam-index DIR] [--minhash perm|oph|superminhash] [--word-bands BxR] [--seq-guard on|off] [--clean marin] [--exact-key norm64|raw128|id] [--max-ws-run N] [--drop-blank|--keep-blank] [--drop-ids FILE]
//!             [--edge signature|lsh-only] [--text-ngram marin] [--big-split marin] [--verify-doc-cap N] [--verify-cluster-cap N]
//!             [--max-chars N (shingle only the first N characters of each text; 0 = all, default)]
//!             [--id-col NAME (copy this input column, e.g. a document id, into the keep files when the input has it)]
//!             [--exempt-col NAME --exempt-values FILE (docs whose NAME is a line of FILE: exact rule only, no fuzzy removal)]
//!             [--shingle word5|char5|auto (default word5; auto = char5 for Hangul/Han/Kana/Thai-dominant docs, word5 otherwise)]
//!             [--min-sim-by ko=X,cjk=X,sea=X,other=X] [--min-cont-by ...] (per script class; unset classes use --min-sim / --min-cont) [--digits zero|keep (default zero: digit runs -> "0")]
//!             [--min-cont C (also similar when the estimated containment of the smaller doc in the larger >= C; 0 = off)]
//!             [--rep-verify (re-decide each cluster against representatives instead of one kept doc per component)]
//!             [--text-cont X [--text-cont-by ko=X,cjk=X,...]] (rep-verify by containment of the text's own n-grams in the
//!             representative: whitespace 3-grams for other/ko, 5-character windows for cjk/sea; e.g. 0.75 = Marin)
//!             [--char-hash fast|b2b] (char shingles / text n-grams: packed codepoints + fmix64, or blake2b as before; default
//!             fast for a new run, that of the --map-from / --append-to run otherwise)
//!             [--word-hash fast|b2b] (word shingles: per-word FNV-1a + 5-word fmix combine, or blake2b of the joined
//!             words as before; default b2b for a new run, which dedup_ref.py reproduces; that of the --map-from /
//!             --append-to run otherwise)
//!             [--lsh 14x8|16x7x2] (MinHash bands over the 112 values: 14 bands of 8, or 16 bands of 7 consecutive + 16 of 7
//!             at stride 16; default 14x8 for a new run, that of the --map-from / --append-to run otherwise)
//!             [--append-to RUN (incremental batch: the files of RUN keep their doc ids and map outputs, files of the globs
//!              not in RUN are new; earlier labels stay and only new docs are written) [--redecide (decide all clusters again,
//!              write every file)]]
//!       queue options: [--stale-sec 600] [--heartbeat-sec 30] [--shard i/N] [--max-tasks M] [--no-wait] [--poll-sec 30]
//!                      [--skip-single (never run cluster/simmerge here; by default the alive worker with the
//!                      most memory runs them, see run/workers)]
//!       background (next to GPU jobs): [--background (SCHED_IDLE, nice 19, idle I/O; pause at CPU pressure > --cpu-psi-hi 20 %
//!                      until < --cpu-psi-lo 5 % for --resume-sec 30, or memory pressure > --mem-psi-hi 10 %; stop cleanly
//!                      when available memory < --min-avail-gb (10% of the host/pod memory limit, at most 64))] [--max-rss-gb G (stop when this process passes G)]
//!       status: tasks done / claimed / stale per stage; locate: --doc ID
//!
//! --out-dir is a dataset directory laid out like the Python tierdata output (data/<config>/train-*.parquet and
//! provenance/.tierdata/<config>/*.json), so the Python l1.dedup(...) / l1.finalize(...) steps can run on it unchanged.

mod blake2b;
mod dedup;
mod decontam;
mod dedup_tables;
mod export;
mod glob;
mod guard;
mod l1;
mod ops;
mod pystr;
mod pytables;
mod queue;
mod regions;
mod stats;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::queue::Task;

fn usage() -> ! {
    eprintln!("{}", include_str!("main.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
    std::process::exit(2)
}

/// --min-sim-by ko=0.85,cjk=0.9 -> [(class index, value)]
fn by_class(m: &HashMap<String, String>, key: &str) -> Vec<(usize, f64)> {
    let Some(v) = m.get(key) else { return Vec::new() };
    v.split(',')
        .map(|x| {
            let (k, val) = x.split_once('=').unwrap_or_else(|| panic!("--{key} class=value,..."));
            let c = dedup::CLS_NAMES.iter().position(|n| *n == k).unwrap_or_else(|| panic!("--{key}: class {k} not in {:?}", dedup::CLS_NAMES));
            (c, val.parse::<f64>().unwrap_or_else(|_| panic!("--{key}: {val}")))
        })
        .collect()
}

fn parse(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let Some(k) = a.strip_prefix("--") else {
            eprintln!("unknown argument {a}");
            usage()
        };
        if k == "no-wait" || k == "dump-sig" || k == "skip-single" || k == "redecide" || k == "background" || k == "rep-verify" || k == "drop-blank" || k == "keep-blank" {
            m.insert(k.to_string(), "1".into());
            i += 1;
            continue;
        }
        let Some(v) = args.get(i + 1) else {
            eprintln!("--{k}: missing value");
            usage()
        };
        m.insert(k.to_string(), v.clone());
        i += 2;
    }
    m
}

fn num(m: &HashMap<String, String>, k: &str, d: usize) -> usize {
    m.get(k).map(|v| v.parse().unwrap_or_else(|_| panic!("--{k} is not a number: {v}"))).unwrap_or(d)
}

fn req<'a>(m: &'a HashMap<String, String>, k: &str) -> &'a str {
    m.get(k).map(|s| s.as_str()).unwrap_or_else(|| {
        eprintln!("--{k} is required");
        usage()
    })
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 2 {
        usage();
    }
    let cmd = argv[1].as_str();
    if cmd == "region-reduce" {
        if let Err(e) = regions::reduce(&argv[2..]) { eprintln!("{e}"); std::process::exit(1); }
        return;
    }
    if cmd == "export" {
        if let Err(e) = export::run(&argv[2..]) {
            eprintln!("export: {e}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "decontam" {
        if let Err(e) = decontam::run(&argv[2..]) { eprintln!("{e}"); std::process::exit(1); }
        return;
    }
    if cmd == "dedup" {
        dedup_main(&argv);
        return;
    }
    let m = parse(&argv[2..]);
    match cmd {
        "l1" | "tasks" => {
            let lang = ops::Lang::parse(m.get("lang").map(|s| s.as_str()).unwrap_or("ko")).unwrap_or_else(|| usage());
            let threads = num(&m, "threads", 16);
            rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
            let out_dir = PathBuf::from(req(&m, "out-dir"));
            let config = req(&m, "config").to_string();
            let cfg = Arc::new(l1::Cfg {
                out_dir: out_dir.clone(),
                config: config.clone(),
                text_col: m.get("text-col").cloned().unwrap_or("text".into()),
                limit_rows: num(&m, "limit-rows", 0),
                pipe: ops::Pipeline::new(lang),
                chunk_rows: num(&m, "chunk-rows", 32768 * threads.max(2)),
                max_rg_inflight: num(&m, "max-rg-inflight", (threads * 2).max(4)),
            });
            let mut files = l1::inputs_of(req(&m, "src")).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            let lf = num(&m, "limit-files", 0);
            if lf > 0 {
                files.truncate(lf);
            }
            let tasks = l1::make_tasks(&cfg, &files, num(&m, "rg-per-task", 0)).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            if cmd == "tasks" {
                for t in &tasks {
                    println!("{}\t{}\t{}", t.id(), if t.is_done() { "done" } else { "todo" }, t.src);
                }
                return;
            }
            let sd = cfg.stats_dir();
            let log = Arc::new(queue::Log::open(&sd.join("logs")));
            let shard = m.get("shard").map(|s| {
                let (a, b) = s.split_once('/').expect("--shard i/N");
                (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
            });
            let q = queue::Queue::new(
                queue::QueueOpts {
                    claims_dir: sd.join("claims"),
                    stale: Duration::from_secs(num(&m, "stale-sec", 600) as u64),
                    heartbeat: Duration::from_secs(num(&m, "heartbeat-sec", 30) as u64),
                    slots: num(&m, "slots", (threads / 8).max(1)),
                    max_tasks: num(&m, "max-tasks", 0),
                    shard,
                    wait: !m.contains_key("no-wait"),
                    poll: Duration::from_secs(num(&m, "poll-sec", 30) as u64),
                },
                log.clone(),
            );
            let t0 = std::time::Instant::now();
            log.say(&format!(
                "L1 start: {} files, {} tasks, threads={threads}, lang={lang:?}, out={}",
                files.len(),
                tasks.len(),
                out_dir.display()
            ));
            let (done, failed) = q.run_all(&tasks);
            let left = tasks.iter().filter(|t| !t.is_done()).count();
            log.say(&format!(
                "L1 done: processed by this worker {done}, failed {failed}, tasks left {left}, {:.1}s",
                t0.elapsed().as_secs_f64()
            ));
            if failed > 0 {
                std::process::exit(1);
            }
        }
        "ops-dump" => {
            // For verification: apply each op separately to the original text (null -> "") and write JSONL (per row [op0, op1, ...]; a drop is null, or {"drop": reason} for fw_quality)
            let lang = ops::Lang::parse(req(&m, "lang")).unwrap_or_else(|| usage());
            let pipe = ops::Pipeline::new(lang);
            let texts = l1::read_texts(req(&m, "in"), m.get("text-col").map(|s| s.as_str()).unwrap_or("text"))
                .unwrap_or_else(|e| panic!("{e}"));
            use rayon::prelude::*;
            let lines: Vec<String> = texts
                .par_iter()
                .map(|t| {
                    let x = t.as_deref().unwrap_or("");
                    let v: Vec<serde_json::Value> = pipe
                        .ops
                        .iter()
                        .map(|o| match pipe.apply(o, x) {
                            ops::OpRes::Same => serde_json::Value::from(x),
                            ops::OpRes::New(s) => serde_json::Value::from(s),
                            ops::OpRes::Drop(r) => match r {
                                Some(r) => serde_json::json!({"drop": r}),
                                None => serde_json::Value::Null,
                            },
                        })
                        .collect();
                    serde_json::to_string(&v).unwrap()
                })
                .collect();
            std::fs::write(req(&m, "out"), lines.join("\n") + "\n").unwrap();
        }
        "bench-ops" => {
            // Single-thread time per op (in pipeline order, stops at the first drop)
            let lang = ops::Lang::parse(req(&m, "lang")).unwrap_or_else(|| usage());
            let pipe = ops::Pipeline::new(lang);
            let texts = l1::read_texts(req(&m, "in"), "text").unwrap();
            let mut tm = vec![0f64; pipe.ops.len()];
            let t0 = std::time::Instant::now();
            for t in &texts {
                let mut cur: String = t.clone().unwrap_or_default();
                for (i, o) in pipe.ops.iter().enumerate() {
                    let s = std::time::Instant::now();
                    let r = pipe.apply(o, &cur);
                    tm[i] += s.elapsed().as_secs_f64();
                    match r {
                        ops::OpRes::Same => {}
                        ops::OpRes::New(x) => cur = x,
                        ops::OpRes::Drop(_) => break,
                    }
                }
            }
            let tot = t0.elapsed().as_secs_f64();
            println!("{} docs {:.2}s = {:.0} docs/s (1 thread, ops only)", texts.len(), tot, texts.len() as f64 / tot);
            for (o, x) in pipe.ops.iter().zip(&tm) {
                println!("  {:45} {:.3}s", o.name, x);
            }
        }
        "merge-stats" => {
            let out_dir = PathBuf::from(req(&m, "out-dir"));
            let sd = out_dir.join("provenance").join(".tierdata").join(req(&m, "config"));
            match l1::merge_stats(&sd) {
                Ok(n) => println!("merged {n} files"),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1)
                }
            }
        }
        _ => usage(),
    }
}

fn raise_nofile() -> usize {
    // partitioned intermediate files are read through a per-process cache of open files
    unsafe {
        let mut r: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut r) == 0 {
            r.rlim_cur = r.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &r);
            libc::getrlimit(libc::RLIMIT_NOFILE, &mut r);
            return r.rlim_cur as usize;
        }
    }
    1024
}

fn guard_options(m: &HashMap<String,String>, bg: bool, prio_msg: Option<String>) -> guard::GuardOpts {
    let fnum = |k: &str, d: f64| m.get(k).map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("--{k}"))).unwrap_or(d);
    guard::GuardOpts {
        cpu_hi: fnum("cpu-psi-hi", if bg { 20.0 } else { 0.0 }),
        cpu_lo: fnum("cpu-psi-lo", 5.0),
        mem_hi: fnum("mem-psi-hi", if bg { 10.0 } else { 0.0 }),
        resume_s: fnum("resume-sec", 30.0),
        max_rss: (fnum("max-rss-gb", 0.0) * 1e9) as u64,
        // default in background mode: 10% of the memory limit (host or pod cgroup), at most 64 GB
        min_avail: m.get("min-avail-gb").map(|_| (fnum("min-avail-gb", 0.0) * 1e9) as u64).unwrap_or(if bg { (guard::mem_limit() / 10).min(64_000_000_000) } else { 0 }),
        prio_msg,
    }
}

fn dedup_main(argv: &[String]) {
    let Some(st) = argv.get(2) else { usage() };
    let m = parse(&argv[3..]);
    let nofile = raise_nofile();
    dedup::FD_CACHE_MAX.store((nofile / 2).clamp(64, 60000), std::sync::atomic::Ordering::Relaxed);
    let threads = num(&m, "threads", 48);
    let bg = m.contains_key("background");
    // background: lowest priority before any thread exists (threads inherit SCHED_IDLE)
    let prio_msg = if bg { Some(guard::lower_priority()) } else { None };
    // 64 MiB stacks (address space; only touched pages cost memory): with ~100 threads, work stealing nests joins of
    // the parallel sort in cluster on one stack, and the 2 MiB default overflowed on a 35-billion-row run
    rayon::ThreadPoolBuilder::new().num_threads(threads).stack_size(64 << 20).build_global().unwrap();
    let run = PathBuf::from(req(&m, "run"));
    let gopts = guard_options(&m, bg, prio_msg);
    let o = dedup::RunOpts {
        threads,
        slots: m.get("slots").map(|_| num(&m, "slots", 1)),
        stale: num(&m, "stale-sec", 600) as u64,
        heartbeat: num(&m, "heartbeat-sec", 30) as u64,
        shard: m.get("shard").map(|s| {
            let (a, b) = s.split_once('/').expect("--shard i/N");
            (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())
        }),
        max_tasks: num(&m, "max-tasks", 0),
        wait: !m.contains_key("no-wait"),
        poll: num(&m, "poll-sec", 30) as u64,
        skip_single: m.contains_key("skip-single"),
    };
    let plan = |m: &HashMap<String, String>| -> Result<(), String> {
        let col = m.get("text-col").cloned().unwrap_or("text".into());
        let map_from = m.get("map-from").map(PathBuf::from);
        let srcs: Vec<(String, String, String)> = if map_from.is_some() && !m.contains_key("sources") {
            Vec::new()
        } else {
            req(m, "sources")
                .split(',')
                .map(|x| {
                    let (a, b) = x.split_once('=').expect("--sources name=glob,...");
                    match a.split_once(':') {
                        Some((n, c)) => (n.to_string(), b.to_string(), c.to_string()),
                        None => (a.to_string(), b.to_string(), col.clone()),
                    }
                })
                .collect()
        };
        let options = dedup::marin::Options::parse(m)?;
        let profile = options.marin;
        let solver = options.solver();
        let use_id = options.exact_key == dedup::marin::ExactKey::Id || options.drop_ids.is_some();
        dedup::make_plan(
            &run,
            &dedup::PlanArgs {
                options,
                sources: srcs,
                limit_rows: num(m, "limit-rows", 0) as u64,
                partitions: num(m, "partitions", 256),
                rg_per_task: num(m, "rg-per-task", 0),
                files_per_task: num(m, "files-per-task", 1),
                min_sim: m.get("min-sim").map(|v| v.parse::<f64>().expect("--min-sim")).unwrap_or(0.7),
                out_dir: m.get("out-dir").cloned(),
                sig_bits: num(m, "sig-bits", 32) as u32,
                map_from,
                max_chars: num(m, "max-chars", if profile { 500_000 } else { 0 }),
                id_col: m.get("id-col").cloned().or_else(|| use_id.then(|| "id".into())),
                exempt_col: m.get("exempt-col").cloned(),
                exempt_values: m.get("exempt-values").map(PathBuf::from),
                append_to: m.get("append-to").map(PathBuf::from),
                redecide: m.contains_key("redecide"),
                shingle: match m.get("shingle").map(|s| s.as_str()) {
                    None if profile => dedup::SH_CHAR,
                    None | Some("word5") => dedup::SH_WORD,
                    Some("char5") => dedup::SH_CHAR,
                    Some("auto") => dedup::SH_AUTO,
                    Some(x) => panic!("--shingle word5|char5|auto (got {x})"),
                },
                min_sim_by: by_class(m, "min-sim-by"),
                min_cont_by: by_class(m, "min-cont-by"),
                keep_digits: match m.get("digits").map(|s| s.as_str()) {
                    None if profile => true,
                    None | Some("zero") => false,
                    Some("keep") => true,
                    Some(x) => panic!("--digits zero|keep (got {x})"),
                },
                min_cont: m.get("min-cont").map(|v| v.parse::<f64>().expect("--min-cont")).unwrap_or(0.0),
                rep_verify: m.contains_key("rep-verify"),
                text_cont: m.get("text-cont").map(|v| v.parse::<f64>().expect("--text-cont")).unwrap_or(if solver { 0.75 } else { 0.0 }),
                text_cont_by: by_class(m, "text-cont-by"),
                lsh: m.get("lsh").map(|v| dedup::LSH_NAMES.iter().position(|n| n == v).unwrap_or_else(|| panic!("--lsh 14x8|16x7x2 (got {v})")) as u8),
                fast_hash: match m.get("char-hash").map(|s| s.as_str()) {
                    None => None,
                    Some("fast") => Some(true),
                    Some("b2b") => Some(false),
                    Some(x) => panic!("--char-hash fast|b2b (got {x})"),
                },
                fast_word: match m.get("word-hash").map(|s| s.as_str()) {
                    None => None,
                    Some("fast") => Some(true),
                    Some("b2b") => Some(false),
                    Some(x) => panic!("--word-hash fast|b2b (got {x})"),
                },
            },
        )
    };
    if st == "status" {
        if let Err(e) = dedup::status(&run, o.stale) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return;
    }
    let log = Arc::new(queue::Log::open(&run.join("logs")));
    if bg || gopts.max_rss > 0 || gopts.min_avail > 0 || gopts.cpu_hi > 0.0 || gopts.mem_hi > 0.0 {
        for d in ["map", "bucket", "need", "gather", "verify", "cluster", "simg", "sim"] {
            guard::add_tmp_dir(run.join(d));
        }
        if let Ok(p) = dedup::load_plan(&run) {
            guard::add_tmp_dir(p.out_dir.clone());
        }
        guard::start(gopts.clone(), log.clone());
    }
    let res = match st.as_str() {
        "plan" => plan(&m),
        "locate" => dedup::load_plan(&run).map(|p| {
            let d: u64 = req(&m, "doc").parse().unwrap();
            match dedup::locate(&p, d) {
                Some((s, f, r)) => println!("{s}\t{f}\t{r}"),
                None => println!("not found"),
            }
        }),
        "all" => (|| {
            if !run.join("plan.json").exists() {
                plan(&m)?;
            }
            let _presence = dedup::register(&run, &o)?;
            for s in dedup::STAGES.iter().copied().chain(["summary"]) {
                dedup::stage(&run, s, &o, &log)?;
            }
            Ok(())
        })(),
        s @ ("cluster" | "simmerge") => dedup::register(&run, &o).and_then(|_presence| dedup::stage(&run, s, &o, &log)),
        s => dedup::stage(&run, s, &o, &log),
    };
    if let Err(e) = res {
        log.say(&format!("error: {e}"));
        std::process::exit(1);
    }
}

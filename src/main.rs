mod arrays;
mod batch;
mod bench;
mod cloud;
mod dim_study;
mod full;
mod index;
mod pack;
mod report;
mod search;
mod wire;
use anyhow::{bail, ensure, Result};
use serde_json::json;
use std::{env, fs::File, path::Path};

fn query(root: &str, queries: &str, row: &str, probes: &str, hosts: &[String]) -> Result<()> {
    let path = Path::new(root);
    let (shape, q) = arrays::array::<f32>(File::open(queries)?)?;
    let j: usize = row.parse()?;
    let d = index::Router::load(path)?.d;
    ensure!(
        shape.len() == 2 && shape[1] == d && j < shape[0],
        "Wrong query shape or row"
    );
    let v = &q[j * d..(j + 1) * d];
    let (hits, counts) = if hosts.is_empty() && path.join("000000000.ivf").is_file() {
        batch::stream_query(Path::new("data"), path, v, probes.parse()?)?
    } else {
        search::Coordinator::open(path, hosts)?.search(v, probes.parse()?)?
    };
    let results: Vec<_> = hits
        .iter()
        .map(|h| json!({"id":h.id,"score":h.score}))
        .collect();
    println!("{}", json!({"scans":counts,"hits":results}));
    Ok(())
}
const USAGE: &str = "distrag commands:
  dim-study energy|bench|suite|single|balance [options]  (see dim-study --help)
  full-build DATA OUT
  label DATA CENTERS START
  freeze DATA CENTERS LABELS OUT
  mirror CENTERS LABELS FREEZE.json OUT
  sample DATA OUT.f32
  full-bench DATA INDEX [PORT ...]
  full-worker DATA INDEX WORKER WORKERS
  full-truth DATA OUT.npz
  serve ROOT WORKER IP:PORT
  pack ROOT OUT P
  query ROOT QUERIES.npy ROW PROBES [HOST:PORT ...]
  bench ROOT TRUTH.npz [HOST:PORT ...]
  cloud-bench ROOT DATA [HOST:PORT ...]
  report
Use zero probes for exhaustive search. Rows and workers are zero-based.";
fn main() -> Result<()> {
    let mut argv = env::args().skip(1);
    let op = argv.next().unwrap_or_default();
    let args: Vec<_> = argv.collect();
    match (op.as_str(), args.as_slice()) {
        ("dim-study", _) => dim_study::run(&args),
        ("full-bench", [data, root, ports @ ..]) => {
            batch::bench(Path::new(data), Path::new(root), ports)
        }
        ("full-worker", [data, root, w, p]) => {
            batch::worker(Path::new(data), Path::new(root), w.parse()?, p.parse()?)
        }
        ("mirror", [c, labels, record, out]) => cloud::mirror(
            Path::new(c),
            Path::new(labels),
            Path::new(record),
            Path::new(out),
        ),
        ("sample", [data, out]) => full::sample_file(Path::new(data), Path::new(out)),
        ("label", [data, c, i]) => cloud::label(Path::new(data), Path::new(c), i.parse()?),
        ("freeze", [data, c, labels, out]) => cloud::freeze(
            Path::new(data),
            Path::new(c),
            Path::new(labels),
            Path::new(out),
        ),
        ("full-build", [data, out]) => full::build(Path::new(data), Path::new(out)),
        ("full-truth", [data, out]) => full::truth(Path::new(data), Path::new(out)),
        ("report", []) => report::render(),
        ("cloud-bench", [root, data, hosts @ ..]) => bench::measured(
            Path::new(root),
            &Path::new(data).join("full-truth.npz"),
            hosts,
            Some(&Path::new(data).join("paired/queries.json")),
        ),
        ("bench", [root, reference, hosts @ ..]) => {
            bench::run(Path::new(root), Path::new(reference), hosts)
        }
        ("serve", [root, index, addr]) => search::serve(Path::new(root), index.parse()?, addr),
        ("pack", [root, target, count]) => {
            pack::repack(Path::new(root), Path::new(target), count.parse()?)
        }
        ("query", [root, queries, row, probes, hosts @ ..]) => {
            query(root, queries, row, probes, hosts)
        }
        ("--help" | "help" | "-h", []) => {
            println!("{USAGE}");
            Ok(())
        }
        _ => bail!("{USAGE}"),
    }
}

"""Run the audit probes with Cargo and score WinRT against the OCR corpus."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-winrt-passes", type=int,
                        help="Fail if fewer corpus images meet their WinRT quality thresholds")
    options = parser.parse_args()
    result = subprocess.run(
        ["cargo", "test", "--locked", "audit_probes::", "--",
         "--ignored", "--nocapture", "--test-threads=1"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    log = result.stdout + result.stderr
    (ROOT / "target/audit-probes.log").write_text(log, encoding="utf-8")
    print(log)
    if result.returncode == 0:
        sys.path.insert(0, str(ROOT))
        from ocr_helper.benchmark import quality
        cases = {case["file"]: case for case in json.loads((ROOT / "tests/fixtures/ocr/corpus.json").read_text(encoding="utf-8"))}
        results = json.loads((ROOT / "target/audit-winrt-quality.json").read_text(encoding="utf-8"))
        if len(results) != len(cases) or {item["file"] for item in results} != set(cases):
            raise RuntimeError("WinRT report does not cover the expected corpus")
        for item in results:
            case = cases[item["file"]]
            item.update(quality(case["lines"], item["lines"]))
            item["pass"] = (not item.get("error") and item["cer"] <= case["max_cer"]
                            and item["wer"] <= case.get("max_wer", float("inf")) and item["missing_lines"] == 0)
        (ROOT / "target/audit-winrt-quality.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        passed = sum(item["pass"] for item in results)
        print(f"WinRT corpus quality gates: {passed}/{len(results)} passed")
        if options.min_winrt_passes is not None:
            if not 1 <= options.min_winrt_passes <= len(cases):
                parser.error("--min-winrt-passes must be between 1 and the corpus size")
            if passed < options.min_winrt_passes:
                print(f"WinRT quality gate requires at least {options.min_winrt_passes} passing images", file=sys.stderr)
                return 1
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

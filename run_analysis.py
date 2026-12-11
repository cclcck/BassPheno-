import settings  # noqa: F401 - initialize runtime settings before numerical imports
import argparse
import sys
from settings import load_config
from analysis_service import AnalysisService

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", default="3-51")
    args = parser.parse_args()
    result = AnalysisService(load_config()).analyze(args.sample)
    print(result["report"])
    print("\nResults directory:", result["files"]["original"].rsplit("original.png", 1)[0])

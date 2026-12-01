"""Generate a local width inspection page without uploading or changing labels."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_width_review import build_width_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, help='CVAT package with source/ and chtr_sidecar.json')
    parser.add_argument('--output', help='New directory; default: PACKAGE/width_review (refuses overwrite)')
    parser.add_argument('--annotations', help='Optional full-task CVAT 1.1 XML/ZIP; preview the importer result')
    parser.add_argument('--widths', choices=['auto', 'preserve', 'estimate'], default='auto')
    parser.add_argument('--sample-id', action='append', help='Inspect only selected samples (repeatable)')
    args = parser.parse_args()
    result = build_width_review(args.package, args.output, args.annotations, args.widths, args.sample_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

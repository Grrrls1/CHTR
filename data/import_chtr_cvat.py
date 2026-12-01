"""Import corrected CVAT labels into a new, independent CHTR LMDB."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_annotations import import_package, REVIEW_FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, help='Original export directory including chtr_sidecar.json')
    parser.add_argument('--annotations', required=True, help='CVAT for images 1.1 XML or exported ZIP')
    parser.add_argument('--output', required=True, help='New LMDB directory (refuses overwrite)')
    parser.add_argument('--widths', choices=['auto', 'preserve', 'estimate'], default='auto')
    parser.add_argument('--reviewer', help='Human reviewer; never set for automated tests')
    parser.add_argument('--reviewed-fields', nargs='+', choices=REVIEW_FIELDS, default=[])
    args = parser.parse_args()
    result = import_package(args.package, args.annotations, args.output, args.widths, args.reviewer, args.reviewed_fields)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

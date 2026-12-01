"""Export existing CHTR labels for correction in CVAT."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_annotations import export_package
from data.cvat_selection import export_all_batches, load_batch, write_candidate_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmdb', required=True)
    parser.add_argument('--output', required=True, help='New package directory (refuses overwrite)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--sample-id', action='append', help='Repeat to select explicit ready IDs')
    source.add_argument('--selection', help='selection.json created by select_chtr_cvat.py')
    batches = parser.add_mutually_exclusive_group()
    batches.add_argument('--batch', type=int, help='One-based batch number in selection plan')
    batches.add_argument('--all-batches', action='store_true', help='Export every planned batch into a new root directory')
    parser.add_argument('--limit', type=int, help='First N ready samples if no explicit IDs; default 1')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.selection:
        if (args.batch is None and not args.all_batches) or args.limit is not None:
            parser.error('--selection requires --batch or --all-batches and cannot be combined with --limit')
        if args.all_batches:
            result = export_all_batches(args.lmdb, args.selection, args.output)
        else:
            selection = load_batch(args.selection, args.batch)
            result = export_package(args.lmdb, args.output, selection['sample_ids'], selection=selection)
            write_candidate_preview(args.output, selection)
            result.update(batch=args.batch, characters=len(selection['characters']))
    else:
        if args.batch is not None or args.all_batches:
            parser.error('--batch/--all-batches requires --selection')
        result = export_package(args.lmdb, args.output, args.sample_id, args.limit or 1)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

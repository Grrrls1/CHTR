"""Rank complete CHTR samples per character without dropping low-scoring characters."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_selection import build_plan, write_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmdb', required=True)
    parser.add_argument('--output', required=True, help='New selection directory')
    parser.add_argument('--per-character', type=int, default=3)
    parser.add_argument('--mask-preference', type=float, default=.95, help='Soft preference, never removes a character')
    parser.add_argument('--batch-characters', type=int, default=25)
    parser.add_argument('--split-file', help='Validate existing split and select only train; must still cover all ready characters')
    args = parser.parse_args()
    plan = build_plan(args.lmdb, args.per_character, args.mask_preference, args.batch_characters, args.split_file)
    write_plan(args.output, plan)
    print(json.dumps(plan['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

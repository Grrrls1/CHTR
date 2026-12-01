"""Create/reuse a CVAT project and upload all regex-matched CHTR batches."""
import argparse
import getpass
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_upload import CvatAPI, discover_batches, upload_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='Directory containing labels.json and batchNNN directories')
    parser.add_argument('--host', default='http://localhost:8080')
    project = parser.add_mutually_exclusive_group()
    project.add_argument('--project-id', type=int, help='Existing project ID; label schema is checked')
    project.add_argument('--project-name', default='CHTR-manual-v1', help='Exact name; creates project if missing')
    parser.add_argument('--batch-regex', default=r'batch[0-9]{3}', help='Full-match regex for immediate subdirectory names')
    parser.add_argument('--task-prefix', default='CHTR-')
    parser.add_argument('--state', help='Progress JSON; default ROOT/upload_state.json')
    parser.add_argument('--username', default=os.environ.get('CVAT_USERNAME'))
    parser.add_argument('--organization', help='Optional organization slug')
    parser.add_argument('--wait-timeout', type=int, default=1800)
    parser.add_argument('--dry-run', action='store_true', help='Validate packages locally; no login or network writes')
    parser.add_argument('--adopt-empty-tasks', action='store_true', help='Opt in to filling matching empty tasks after verifying filenames; nonempty annotations are preserved')
    args = parser.parse_args()
    if args.wait_timeout <= 0:
        parser.error('--wait-timeout must be positive')
    batches = discover_batches(args.root, args.batch_regex)
    print(json.dumps(dict(matched_batches=len(batches), images=sum(b['images'] for b in batches),
                          shapes=sum(b['shapes'] for b in batches), first=batches[0]['name'], last=batches[-1]['name']), ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    api = CvatAPI(args.host, args.organization, args.wait_timeout)
    token = os.environ.get('CVAT_TOKEN')
    if token:
        api.login(token=token)
    else:
        username = args.username or input('CVAT username: ')
        password = os.environ.get('CVAT_PASSWORD') or getpass.getpass('CVAT password: ')
        api.login(username, password)
    result = upload_batches(api, args.root, batches, args.state or str(Path(args.root) / 'upload_state.json'),
                            args.project_id, args.project_name, args.task_prefix, args.adopt_empty_tasks)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('Interrupted. Rerun the same command and state file to resume.', file=sys.stderr)
        sys.exit(130)

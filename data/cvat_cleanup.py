"""Plan exact upload-journal task cleanup; snapshot annotations before explicitly confirmed deletion."""
import argparse
import getpass
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cvat_upload import CvatAPI
from data.cvat_annotations import new_directory, require, sha, write_json


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())


def make_plan(state_file, task_ids=None):
    state = json.loads(Path(state_file).read_text())
    require(state.get('schema') == 'chtr-cvat-upload-v1', 'Unsupported upload journal')
    context = state['context']
    project = state.get('project_id')
    require(type(project) is int and project > 0, 'Missing project ID')
    tasks = []
    for batch, row in sorted(state['batches'].items()):
        if 'task_id' not in row:
            continue
        require(re.fullmatch(r'batch[0-9]+', batch), 'Unexpected batch name')
        require(type(row['task_id']) is int and row['task_id'] > 0, 'Invalid task ID')
        require(row['task_name'] == context['prefix'] + batch, 'Task name differs from journal prefix')
        # Existing manually created tasks are deliberately outside this cleanup plan.
        if row.get('phase') == 'existing_preserved':
            continue
        tasks.append(dict(id=row['task_id'], name=row['task_name'], batch=batch,
                          phase=row.get('phase'), signature=row['signature']))
    require(tasks and len({t['id'] for t in tasks}) == len(tasks), 'Empty/duplicate task IDs')
    if task_ids is not None:
        requested = set(task_ids)
        require(requested and requested <= {t['id'] for t in tasks}, 'Requested IDs not in this upload journal')
        tasks = [t for t in tasks if t['id'] in requested]
    plan = dict(schema='chtr-cvat-cleanup-v1', host=context['host'], organization=context.get('organization'),
                project_id=project, source_root=context['root'], tasks=tasks,
                journal_sha256=sha(Path(state_file).read_bytes()),
                warning='Deleting a task also deletes its jobs, annotations and server data. Project is retained.')
    plan['plan_sha256'] = digest(plan)
    return plan


def check_plan(plan):
    require(plan.get('schema') == 'chtr-cvat-cleanup-v1', 'Unsupported cleanup plan')
    require(digest({k: v for k, v in plan.items() if k != 'plan_sha256'}) == plan['plan_sha256'],
            'Plan changed; generate a new plan')
    require(plan['tasks'] and len({t['id'] for t in plan['tasks']}) == len(plan['tasks']), 'Invalid plan IDs')


def task_snapshot(api, plan, task):
    detail = api.request('GET', '/api/tasks/%d' % task['id'])
    require(detail['name'] == task['name'] and detail['project_id'] == plan['project_id'],
            'Task renamed/moved; refusing: %s' % task['id'])
    return dict(task=detail,
                labels=api.pages('/api/labels', dict(task_id=task['id'])),
                data=api.request('GET', '/api/tasks/%d/data/meta' % task['id']),
                annotations=api.request('GET', '/api/tasks/%d/annotations' % task['id']),
                jobs=api.pages('/api/jobs', dict(task_id=task['id'])))


def snapshot_tasks(api, plan, output):
    check_plan(plan)
    require(api.host == plan['host'] and api.organization == plan['organization'], 'Server mismatch')
    manifest = dict(schema='chtr-cvat-cleanup-snapshot-v1', plan_sha256=plan['plan_sha256'], tasks=[])
    with new_directory(output) as out:
        write_json(out / 'plan.json', plan)
        for task in plan['tasks']:
            folder = Path(plan['source_root']) / task['batch']
            # A live annotation snapshot alone is not a media backup.
            for name, key in [('images.zip', 'images_sha256'), ('annotations.xml', 'annotations_sha256')]:
                require(sha((folder / name).read_bytes()) == task['signature'][key],
                        'Original source package missing/changed; preserve media before cleanup: ' + str(folder))
            snapshot = task_snapshot(api, plan, task)
            name = 'task_%d.json' % task['id']
            write_json(out / name, snapshot)
            manifest['tasks'].append(dict(id=task['id'], file=name, sha256=digest(snapshot)))
        write_json(out / 'manifest.json', manifest)
    return manifest


def delete_tasks(api, plan, snapshots, confirmation):
    check_plan(plan)
    require(api.host == plan['host'] and api.organization == plan['organization'], 'Server mismatch')
    expected = 'DELETE-project-%d-%d-%s' % (plan['project_id'], len(plan['tasks']), plan['plan_sha256'][:8])
    require(confirmation == expected, 'Explicit confirmation required: --confirm ' + expected)
    root = Path(snapshots)
    manifest = json.loads((root / 'manifest.json').read_text())
    require(manifest.get('schema') == 'chtr-cvat-cleanup-snapshot-v1'
            and manifest['plan_sha256'] == plan['plan_sha256'], 'Snapshot belongs to another plan')
    entries = {r['id']: r for r in manifest['tasks']}
    require(set(entries) == {t['id'] for t in plan['tasks']}, 'Incomplete snapshot coverage')
    # Preflight ALL tasks before the first deletion; any changed work aborts the batch.
    for task in plan['tasks']:
        entry = entries[task['id']]
        require(entry['file'] == 'task_%d.json' % task['id'], 'Invalid snapshot path')
        saved = json.loads((root / entry['file']).read_text())
        require(digest(saved) == entry['sha256'], 'Snapshot changed')
        require(digest(task_snapshot(api, plan, task)) == entry['sha256'],
                'Task changed after snapshot; create a new snapshot before deletion')
    deleted = []
    for task in plan['tasks']:
        # Check again immediately before deletion. Stop concurrent editing first.
        require(digest(task_snapshot(api, plan, task)) == entries[task['id']]['sha256'],
                'Concurrent task update; deletion stopped')
        api.request('DELETE', '/api/tasks/%d' % task['id'])
        deleted.append(task['id'])
        write_json(root / 'deletion_receipt.json', dict(plan_sha256=plan['plan_sha256'], deleted_task_ids=deleted))
    return deleted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'snapshot', 'delete'])
    p.add_argument('--state', help='Original upload journal, for plan')
    p.add_argument('--plan', required=True, help='New plan output or existing exact plan input')
    p.add_argument('--snapshots', help='Annotation snapshots directory; media remain in original packages')
    p.add_argument('--confirm')
    p.add_argument('--task-id', action='append', type=int, help='For plan only: exact journal ID subset; repeatable')
    a = p.parse_args()
    if a.action == 'plan':
        require(a.state and not Path(a.plan).exists(), 'Provide --state and a NEW --plan path')
        plan = make_plan(a.state, a.task_id)
        with Path(a.plan).open('x', encoding='utf-8') as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)
        print(json.dumps(dict(project_id=plan['project_id'], count=len(plan['tasks']),
                              ids=[t['id'] for t in plan['tasks']], plan_sha256=plan['plan_sha256']), indent=2))
        return
    require(a.snapshots, '--snapshots required')
    plan = json.loads(Path(a.plan).read_text())
    check_plan(plan)
    api = CvatAPI(plan['host'], plan['organization'])
    if os.environ.get('CVAT_TOKEN'):
        api.login(token=os.environ['CVAT_TOKEN'])
    else:
        api.login(os.environ.get('CVAT_USERNAME') or input('CVAT username: '),
                  os.environ.get('CVAT_PASSWORD') or getpass.getpass('CVAT password: '))
    result = (snapshot_tasks(api, plan, a.snapshots) if a.action == 'snapshot'
              else delete_tasks(api, plan, a.snapshots, a.confirm))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

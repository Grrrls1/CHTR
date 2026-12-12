"""Record local training progress and publish just the report to GitHub."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import quote
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
STATE = WORKSPACE / '.progress_monitor'
RUN = ROOT / 'models/runs/transfer256/run_20261204_main_v1'
BASELINE = ROOT / 'models/runs/stroke_bridge/eval_20261204_original_transfer_val1000_v1'
REPORT_REL = 'models/reports/HiWTR_256维训练进度.md'
BRANCH = 'progress/transfer256'
REMOTE = 'git@github.com:Grrrls1/CHTR.git'
TZ = ZoneInfo('Asia/Shanghai')
STAGES = ['casia_point', 'casia_stroke', 'book_point', 'book_stroke', 'book_bridge']
LABELS = dict(casia_point='CASIA 点层', casia_stroke='CASIA 笔画层',
              book_point='书法点层迁移', book_stroke='书法笔画层迁移', book_bridge='空间桥梁')


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def tail(path, size=65536):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - size))
            return stream.read().decode('utf-8', errors='replace').splitlines()
    except OSError:
        return []


def run(command, *, cwd=None, env=None, data=None, timeout=180, check=True):
    result = subprocess.run(command, cwd=cwd, env=env, input=data,
                            capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError('Command failed: ' + ' '.join(command[:4]) + '\n' + result.stderr[-2000:])
    return result


def collect():
    now = datetime.now(TZ)
    jobs = {}
    submission = read(RUN / 'job_submission.json', {})
    baseline_job = str(submission.get('baseline_evaluation', 4560))
    audit_job = str(submission.get('gpu_audit', 4561))
    main_job = str(submission.get('main_training', 4562))
    job_ids = (baseline_job, audit_job, main_job)
    scheduler_errors = []
    try:
        result = run(['/usr/bin/sacct', '-n', '-P', '-X', '-j', ','.join(job_ids),
                      '--format=JobIDRaw,JobName,State,Elapsed,ExitCode'], timeout=20, check=False)
        if result.returncode and 'accounting storage is disabled' not in result.stderr:
            scheduler_errors.append('sacct: ' + result.stderr.strip()[:200])
        for line in result.stdout.splitlines():
            fields = line.split('|')
            if len(fields) >= 5 and fields[0].strip() in job_ids:
                jobs[fields[0].strip()] = dict(name=fields[1], state=fields[2], elapsed=fields[3], detail='exit ' + fields[4])
    except (OSError, subprocess.TimeoutExpired) as error:
        scheduler_errors.append('sacct: ' + type(error).__name__)
    try:
        result = run(['/usr/bin/squeue', '-h', '-u', str(os.getuid()),
                      '-o', '%i|%j|%T|%M|%R'], timeout=20, check=False)
        if result.returncode:
            scheduler_errors.append('squeue: ' + result.stderr.strip()[:200])
        for line in result.stdout.splitlines():
            fields = line.split('|')
            if len(fields) == 5 and fields[0].strip() in job_ids:
                jobs[fields[0].strip()] = dict(name=fields[1], state=fields[2], elapsed=fields[3], detail=fields[4])
    except (OSError, subprocess.TimeoutExpired) as error:
        scheduler_errors.append('squeue: ' + type(error).__name__)
    baseline_summary = read(BASELINE / 'val1000/summary.json')
    baseline_progress = '等待逐字输出'
    for line in tail(WORKSPACE / 'logs' / ('hiwtr-original-val1000-' + baseline_job + '.out')):
        match = re.search(r'\[bridge-val\] (\d+)/1000 ([\d.]+)s', line)
        if match:
            baseline_progress = f'{match[1]}/1000；推理已用 {match[2]} 秒'
    if baseline_summary:
        baseline_progress = '1000/1000，评估完成'
    stages = []
    for name in STAGES:
        folder = RUN / name
        status = read(folder / 'training_status.json', {})
        config = read(folder / 'config.json', read(RUN / 'configs' / (name + '.template.json'), {}))
        last = {}; validation = {}
        for line in tail(folder / 'metrics.jsonl'):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            last = record
            if record.get('kind') == 'validation' or 'validation' in record:
                validation = record
        complete = status.get('reason') in ('epochs', 'early_stopping') or status.get('state') == 'complete'
        state = '完成' if complete else '运行中' if last else '尚未开始'
        checkpoints = []
        for filename in ('last.pt', 'best.pt'):
            path = folder / filename
            if path.exists():
                stat = path.stat()
                checkpoints.append(dict(name=filename, mib=round(stat.st_size / 1024**2, 1),
                                        modified=datetime.fromtimestamp(stat.st_mtime, TZ).strftime('%m-%d %H:%M:%S')))
        stages.append(dict(name=name, label=LABELS[name], state=state,
                           epoch=status.get('epoch', last.get('epoch')),
                           max_epochs=config.get('epochs'), step=status.get('step', last.get('step')),
                           loss=last.get('loss', last.get('train_loss')),
                           best=status.get('best_selection_score', last.get('best_selection_score', last.get('best'))),
                           batch_size=config.get('batch_size', config.get('effective_char_batch')),
                           microbatch_size=config.get('microbatch_size', config.get('point_microbatch')),
                           char_microbatch=config.get('char_microbatch'),
                           eval_batch_size=config.get('eval_batch_size', config.get('point_eval_batch')),
                           num_workers=config.get('num_workers', 0),
                           update_seconds=last.get('update_seconds'),
                           data_wait_seconds=last.get('data_wait_seconds'),
                           strokes_per_second=last.get('strokes_per_second'),
                           latest_validation=validation, checkpoints=checkpoints))
    metrics = {}
    references = dict(original=BASELINE / 'val1000/summary.json',
                      none=ROOT / 'models/runs/stroke_bridge/run_20261201_none_v1/val_epoch_004/summary.json',
                      token=ROOT / 'models/runs/stroke_bridge/run_20261201_token_v1/val_epoch_002/summary.json',
                      token_spatial=ROOT / 'models/runs/stroke_bridge/run_20261201_token_spatial_v1/val_epoch_004/summary.json',
                      transfer256=RUN / 'book_transfer_val1000/summary.json',
                      transfer256_bridge=RUN / 'book_bridge_val1000/summary.json')
    for name, path in references.items():
        summary = read(path)
        if summary:
            metrics[name] = {key: summary.get(key) for key in
                             ['image_char_iou', 'ordered_trajectory_iou', 'ldtw_px',
                              'aligned_endpoint_l2_px', 'point_truncated']}
    errors = []
    for job, prefix in [(baseline_job, 'hiwtr-original-val1000'), (audit_job, 'hiwtr-256-audit'),
                        (main_job, 'hiwtr-transfer256-main')]:
        for line in tail(WORKSPACE / 'logs' / (prefix + '-' + job + '.err'), 16384):
            if 'DUE TO JOB REQUEUE' in line:
                continue
            if re.search(r'Traceback|Error:|Exception:|out of memory|Killed|CANCELLED|TIMEOUT|slurmstepd: error', line, re.I):
                errors.append(job + ': ' + line[:350])
    audit = read(RUN / 'audit.json')
    pipeline = read(RUN / 'status.json', {})
    for job, completed in [(baseline_job, bool(baseline_summary)),
                           (audit_job, bool(audit and audit.get('passed'))),
                           (main_job, pipeline.get('state') == 'complete')]:
        if completed and job not in jobs:
            jobs[job] = dict(state='COMPLETED', elapsed=None, detail='本地完成记录确认')
    latest_progress = ''
    for line in tail(WORKSPACE / 'logs' / ('hiwtr-transfer256-main-' + main_job + '.out'), 32768):
        if line.startswith('[ordered-eval]') or line.startswith('[bridge-val]'):
            latest_progress = line
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('kind') == 'evaluation_progress':
            latest_progress = f"验证笔画 {event.get('strokes')}/{event.get('total')}；{event.get('percent')}%；预计剩余 {event.get('eta_seconds')} 秒"
        elif event.get('kind') == 'train':
            latest_progress = f"训练 epoch {event.get('epoch')}，step {event.get('step')}，loss {event.get('loss')}"
    return dict(time=now.strftime('%Y-%m-%d %H:%M:%S %Z'), timestamp=int(now.timestamp()),
                jobs=jobs, scheduler_errors=scheduler_errors,
                pipeline=pipeline, audit=audit, latest_progress=latest_progress,
                baseline=baseline_progress, baseline_comparison=read(BASELINE / 'comparison_status.json', {}),
                stages=stages, metrics=metrics, errors=errors[-8:],
                job_ids=dict(baseline=baseline_job, audit=audit_job, main=main_job),
                recovery=read(RUN / 'recovery.json'))


def cell(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value).replace('|', '/').replace('\n', ' ')


def render(snapshot, history):
    lines = ['# HiWTR 256维训练进度', '', '更新时间：' + snapshot['time'] + '（北京时间）。', '',
             '每两小时自动记录一次作业状态、训练进度、验证指标和异常信息，并上传到 GitHub。', '',
             '## 当前作业', '', '| 作业 | 内容 | 状态 | 运行时间 | 节点或等待原因 |',
             '| --- | --- | --- | --- | --- |']
    ids = snapshot['job_ids']
    for job, label in [(ids['baseline'], '原始64维迁移权重 val1000 补评'), (ids['audit'], '256维GPU容量检查'),
                       (ids['main'], '256维完整迁移与空间桥梁主训练')]:
        state = snapshot['jobs'].get(job, {})
        lines.append('| ' + ' | '.join(map(cell, [job, label, state.get('state', '无调度记录'), state.get('elapsed'), state.get('detail')])) + ' |')
    lines += ['', '原始权重补评：' + snapshot['baseline'] + '。', '',
              '主流程状态：' + cell(snapshot['pipeline'].get('state')) +
              '；当前阶段：' + cell(snapshot['pipeline'].get('stage')) + '。', '',
              '最近运行进度：' + (cell(snapshot.get('latest_progress')) if snapshot.get('latest_progress') else '尚无主训练输出') + '。', '',
              '## 五阶段训练', '', '| 阶段 | 状态 | epoch / 上限 | optimizer step | 最近训练loss | 已记录最佳验证分数 |',
              '| --- | --- | --- | ---: | ---: | ---: |']
    for stage in snapshot['stages']:
        progress = cell(stage['epoch']) + ' / ' + cell(stage['max_epochs'])
        lines.append('| ' + ' | '.join(map(cell, [stage['label'], stage['state'], progress,
                                                   stage['step'], stage['loss'], stage['best']])) + ' |')
    lines += ['', 'S、P与桥梁均为256维，空间条件共17个token。CASIA预训练后依次做书法迁移和空间桥梁训练。', '',
              '各阶段验证分数口径不同：CASIA与书法迁移阶段采用各自配置的AIoU；最终桥梁阶段采用完整两阶段ImageCharIoU。', '']
    lines += ['## 当前批次配置', '', '| 阶段 | 有效batch | 单次处理microbatch | 验证batch | 数据加载进程 |',
              '| --- | --- | --- | --- | ---: |']
    for stage in snapshot['stages']:
        unit = '笔' if stage['name'].endswith('_point') else '字'
        micro = cell(stage['microbatch_size']) + unit
        if stage['name'].endswith('_bridge'):
            micro = cell(stage['char_microbatch']) + '字 / 点层' + cell(stage['microbatch_size']) + '笔'
        lines.append('| ' + ' | '.join(map(cell, [stage['label'], cell(stage['batch_size']) + unit,
                     micro, stage['eval_batch_size'], stage['num_workers']])) + ' |')
    for stage in snapshot['stages']:
        if stage.get('strokes_per_second') is not None:
            lines += ['', stage['label'] + '最近一次更新：' + cell(stage['update_seconds']) + '秒；数据等待' +
                      cell(stage['data_wait_seconds']) + '秒；吞吐' + cell(stage['strokes_per_second']) + '笔/秒。']
    lines.append('')
    if snapshot['audit']:
        audit = snapshot['audit']
        lines += ['GPU检查：' + ('通过' if audit.get('passed') else '未通过') + '；设备：' + cell(audit.get('device')) + '。', '']
        for check in audit.get('checks', []):
            lines.append('- ' + check['name'] + '：峰值显存 ' +
                         f"{check['peak_allocated_bytes'] / 1024**3:.2f} GiB，2步耗时 {check['seconds']:.1f} 秒。")
        lines.append('')
    lines += ['## 同一val1000的已有结果', '',
              '| 模型 | ImageCharIoU ↑ | OrdIoU ↑ | LDTW px ↓ | 终点误差 px ↓ | 截断笔画数 ↓ |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    labels = dict(original='原始64维迁移', none='64维无桥梁补训', token='64维token',
                  token_spatial='64维token_spatial', transfer256='256维迁移', transfer256_bridge='256维空间桥梁')
    for name, label in labels.items():
        values = snapshot['metrics'].get(name, {})
        lines.append('| ' + ' | '.join(map(cell, [label, *[values.get(key) for key in
            ['image_char_iou', 'ordered_trajectory_iou', 'ldtw_px', 'aligned_endpoint_l2_px', 'point_truncated']]])) + ' |')
    lines += ['', '所有上表结果均为同一val1000上的纯图像串联评价；“—”表示尚无结果。64维与256维的训练历史和选优范围不同，维度与桥梁的独立收益留待匹配预算的消融确认。', '',
              '## 异常与检查', '']
    for error in snapshot['errors'] + snapshot['scheduler_errors']:
        lines.append('- ' + cell(error))
    if not snapshot['errors'] and not snapshot['scheduler_errors']:
        lines.append('本次检查未在这些作业的日志尾部发现异常关键字，Slurm查询成功。')
    checkpoints = [stage['label'] + ' ' + c['name'] + ' ' + c['modified']
                   for stage in snapshot['stages'] for c in stage['checkpoints']]
    if snapshot.get('recovery'):
        recovery = snapshot['recovery']
        lines += ['', '最近修复：' + recovery.get('summary', '') + '。', '']
    if snapshot['pipeline'].get('error'):
        lines += ['', '流程错误：' + cell(snapshot['pipeline']['error']) + '。', '']
    lines += ['', 'Slurm未启用历史记账；离开队列的已完成作业以本地完成记录确认。', '',
              '最近checkpoint：' + ('；'.join(checkpoints) if checkpoints else '尚未生成256维训练checkpoint') + '。', '',
              '## 更新历史', '', '| 北京时间 | 补评进度 | 主流程 | 当前训练阶段与步数 | 异常条数 |',
              '| --- | --- | --- | --- | ---: |']
    for item in reversed(history):
        active = next((s for s in item['stages'] if s['state'] == '运行中'), None)
        stage = (active['label'] + ' step ' + cell(active['step'])) if active else '—'
        lines.append('| ' + ' | '.join(map(cell, [item['time'], item['baseline'],
                   item['pipeline'].get('state'), stage, len(item['errors']) + len(item['scheduler_errors'])])) + ' |')
    return '\n'.join(lines) + '\n'


def publish(report, timestamp):
    bare = STATE / 'publisher.git'
    env = os.environ.copy()
    agent = read(STATE / 'ssh_agent.json', {})
    if not env.get('SSH_AUTH_SOCK') and agent.get('SSH_AUTH_SOCK'):
        env['SSH_AUTH_SOCK'] = agent['SSH_AUTH_SOCK']
    env['GIT_SSH_COMMAND'] = 'ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=yes'
    if not bare.exists():
        run(['/usr/bin/git', 'init', '--bare', str(bare)])
        run(['/usr/bin/git', '--git-dir', str(bare), 'remote', 'add', 'origin', REMOTE])
    git = ['/usr/bin/git', '--git-dir', str(bare)]
    run(git + ['config', 'user.name', 'Grrrls1'])
    run(git + ['config', 'user.email', 'Grrrls1@users.noreply.github.com'])
    run(git + ['config', 'remote.origin.promisor', 'true'])
    run(git + ['config', 'remote.origin.partialclonefilter', 'blob:none'])

    for attempt in range(3):
        remote = run(git + ['ls-remote', '--heads', 'origin', 'refs/heads/' + BRANCH], env=env, timeout=90)
        source = 'refs/heads/' + BRANCH if remote.stdout.strip() else 'refs/heads/main'
        run(git + ['fetch', '--no-tags', '--filter=blob:none', '--depth=1', 'origin', source], env=env, timeout=180)
        parent = run(git + ['rev-parse', 'FETCH_HEAD']).stdout.strip()
        # fast-import updates one path from the parent's tree without creating
        # an index or reading unrelated file blobs from the partial clone.
        content = report.read_text()
        message = 'Update transfer256 progress ' + timestamp + '\n'
        candidate = f'refs/heads/report-candidate-{os.getpid()}-{attempt}'
        epoch = int(datetime.now(TZ).timestamp())
        stream = (f'blob\nmark :1\ndata {len(content.encode("utf-8"))}\n{content}\n'
                  f'commit {candidate}\ncommitter Grrrls1 <Grrrls1@users.noreply.github.com> {epoch} +0800\n'
                  f'data {len(message.encode("utf-8"))}\n{message}\nfrom {parent}\n'
                  f'M 100644 :1 {json.dumps(REPORT_REL, ensure_ascii=False)}\n\ndone\n')
        run(git + ['fast-import', '--quiet', '--done'], env=env, data=stream)
        commit = run(git + ['rev-parse', candidate]).stdout.strip()
        changed = run(git + ['-c', 'core.quotePath=false', 'diff-tree', '--no-renames', '--no-commit-id', '--name-only', '-r', parent, commit], env=env).stdout.splitlines()
        if changed != [REPORT_REL]:
            raise ValueError('publication must change only the progress report')
        result = run(git + ['push', 'origin', commit + ':refs/heads/' + BRANCH], env=env, timeout=180, check=False)
        if result.returncode == 0:
            return commit
        if attempt == 2:
            raise RuntimeError('GitHub push failed: ' + result.stderr[-2000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'monitor.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another progress update is running; skipped', flush=True)
            return
        snapshot = collect()
        history = read(STATE / 'history.json', [])
        bucket = snapshot['timestamp'] // 7200
        if history and history[-1]['timestamp'] // 7200 == bucket:
            history[-1] = snapshot
        else:
            history.append(snapshot)
        atomic(STATE / 'history.json', json.dumps(history, ensure_ascii=False, indent=2) + '\n')
        report = ROOT / REPORT_REL
        atomic(report, render(snapshot, history))
        publication = dict(time=snapshot['time'], report=str(report), branch=BRANCH,
                           state='local_only', schedule='0 */2 * * * Asia/Shanghai')
        if args.publish:
            try:
                publication.update(commit=publish(report, snapshot['time']), state='published',
                                   url='https://github.com/Grrrls1/CHTR/blob/' + BRANCH + '/' + quote(REPORT_REL))
            except Exception as error:
                publication.update(state='failed', error=str(error))
                atomic(STATE / 'publication.json', json.dumps(publication, ensure_ascii=False, indent=2) + '\n')
                raise
        atomic(STATE / 'publication.json', json.dumps(publication, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(publication, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

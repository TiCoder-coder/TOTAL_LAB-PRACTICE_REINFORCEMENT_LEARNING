"""Semantic validation for M03 demo artifacts; never starts training."""
from dataclasses import asdict
from math import isfinite

import numpy as np

from ...config.experiment_config import ExperimentConfig, build_seed_schedule
from ..contracts import EnvironmentInfo, EpisodeResult, RunKey, Transition
from .q_learning_checkpoint import json_ready


def config_from_dict(values):
    return ExperimentConfig(**{**values, 'decays':tuple(values['decays']), 'base_seeds':tuple(values['base_seeds'])})


def validate_result(manifest, history, diagnostics, q_table, trace):
    """Reject incomplete budgets, mixed identity, reordered history and false diagnostics."""
    cfg = config_from_dict(manifest['config'])
    if len(cfg.decays)!=1 or len(cfg.base_seeds)!=1:
        raise ValueError('Run phải có một decay và một seed')
    key = RunKey(**manifest['run_key'])
    if key != RunKey('q_learning',format(cfg.decays[0],'.15g'),cfg.base_seeds[0]):
        raise ValueError('RunKey khác config')
    seeds = asdict(build_seed_schedule(key.base_seed,cfg.evaluation_episodes))
    if json_ready(seeds)!=json_ready(manifest['seeds']):
        raise ValueError('Seed schedule khác config')
    env_values = {**manifest['environment'], 'map_rows':tuple(manifest['environment']['map_rows']),
                  'action_labels':tuple(manifest['environment']['action_labels'])}
    env = EnvironmentInfo(**env_values)
    if env.env_id!=cfg.env_id or env.is_slippery!=cfg.is_slippery or len(env.map_rows)!=int(cfg.map_name.split('x')[0]):
        raise ValueError('Environment khác config')
    if cfg.max_episode_steps is not None and env.effective_horizon!=cfg.max_episode_steps:
        raise ValueError('Horizon khác config')
    if len(history)!=cfg.training_episodes or manifest['completed_episodes']!=cfg.training_episodes:
        raise ValueError('History không đủ ngân sách episode')
    expected_epsilon=cfg.epsilon_start
    step_sums=[]; goal_sums=[]; steps=goals=0
    for i,row in enumerate(history,1):
        if row['episode']!=i or type(row['episode']) is not int:
            raise ValueError(f'History thiếu/trùng/sai thứ tự episode {i}')
        episode=EpisodeResult(**{k:v for k,v in row.items() if k!='epsilon_used'})
        if episode.truncated and episode.steps!=env.effective_horizon:
            raise ValueError(f'Truncation sai horizon tại episode {i}')
        if episode.steps>env.effective_horizon:
            raise ValueError(f'History vượt horizon tại episode {i}')
        eps=row['epsilon_used']
        if isinstance(eps,bool) or not isinstance(eps,(int,float)) or not isfinite(eps) or not np.isclose(eps,expected_epsilon,rtol=0,atol=1e-14):
            raise ValueError(f'Epsilon sai tại episode {i}')
        expected_epsilon=max(cfg.epsilon_floor,expected_epsilon*cfg.decays[0])
        steps+=episode.steps;goals+=episode.outcome=='goal'
        step_sums.append(steps);goal_sums.append(goals)
    shape=(env.n_states,env.n_actions)
    if q_table.shape!=shape or q_table.dtype!=np.float64 or not np.isfinite(q_table).all():
        raise ValueError('Q-table sai shape/dtype hoặc không hữu hạn')
    expected_milestones=list(range(cfg.diagnostic_interval,cfg.training_episodes+1,cfg.diagnostic_interval))
    if not expected_milestones or expected_milestones[-1]!=cfg.training_episodes:
        expected_milestones.append(cfg.training_episodes)
    if [d['episode'] for d in diagnostics]!=expected_milestones:
        raise ValueError('Diagnostics thiếu/trùng/sai thứ tự mốc')
    old_q=np.zeros(shape);old_visits=np.zeros(shape,dtype=np.int64)
    terminal=[i for i,tile in enumerate(''.join(env.map_rows)) if tile in 'HG']
    for d in diagnostics:
        q=np.asarray(d['q_snapshot']);visits=np.asarray(d['visits'])
        if q.shape!=shape or visits.shape!=shape or not np.issubdtype(visits.dtype,np.integer) or not np.isfinite(q).all():
            raise ValueError('Diagnostics sai shape/dtype/giá trị')
        if np.any(visits<old_visits) or int(visits.sum())!=step_sums[d['episode']-1]:
            raise ValueError('Visits không khớp steps hoặc bị giảm')
        if d['distinct_pairs']!=int(np.count_nonzero(visits)):
            raise ValueError('Distinct pairs không khớp visits')
        if not np.isclose(d['max_abs_delta'],np.max(np.abs(q-old_q)),rtol=0,atol=1e-14):
            raise ValueError('K10 không khớp snapshot')
        if np.any(visits[terminal]) or np.any(q[terminal]) or np.any(q[visits==0]):
            raise ValueError('Terminal/unvisited Q hoặc visits sai')
        old_q=q;old_visits=visits
    if not np.array_equal(q_table,old_q):
        raise ValueError('Snapshot cuối không khớp Q-table')
    if trace is not None:
        validate_trace(trace,cfg,history,shape)
        if manifest.get('trace_is_off_policy_example') is not trace['off_policy_example']:
            raise ValueError('Nhãn trace không khớp nội dung')
    elif manifest.get('trace_is_off_policy_example',False):
        raise ValueError('Manifest tuyên bố trace nhưng thiếu dữ liệu')


def validate_trace(trace,cfg,history,shape):
    transition=Transition(**trace['transition']);transition.validate(*shape)
    episode,step=trace['episode'],trace['step']
    if type(episode) is not int or not 1<=episode<=len(history):
        raise ValueError('Trace episode không hợp lệ')
    if type(step) is not int or not 1<=step<history[episode-1]['steps']:
        raise ValueError('Trace không có bước kế tiếp trong episode')
    if transition.terminated or transition.truncated or transition.reward!=0:
        raise ValueError('Trace phải có transition chưa kết thúc')
    if trace['epsilon_used']!=history[episode-1]['epsilon_used']:
        raise ValueError('Trace epsilon khác history')
    row=np.asarray(trace['next_q_row'],dtype=np.float64)
    action=trace['actual_next_action']
    if row.shape!=(shape[1],) or not np.isfinite(row).all() or type(action) is not int or not 0<=action<shape[1]:
        raise ValueError('Trace Q row/action sai')
    old=trace['old_q'];bootstrap=float(row.max());target=transition.reward+cfg.gamma*bootstrap
    for name,expected in [('bootstrap_value',bootstrap),('actual_next_action_q',float(row[action])),
                          ('target',target),('td_error',target-old),('new_q',old+cfg.alpha*(target-old))]:
        if not np.isclose(trace[name],expected,rtol=0,atol=1e-14):
            raise ValueError(f'Trace {name} sai')
    if type(trace['off_policy_example']) is not bool or trace['off_policy_example']!=(float(row[action])<bootstrap):
        raise ValueError('Trace off-policy label sai')

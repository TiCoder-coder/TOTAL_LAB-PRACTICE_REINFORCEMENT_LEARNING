"""Figures for the fixed Lab 2 E01 report."""

from html import escape

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

from ..contracts import EpisodeResult
from ..environments.factory import make_env
from ..experiments.history import summarize
from ..policies.epsilon_greedy import choose_action
from .learning_curves import plot_decay_comparison, plot_learning_curves


def replay_table(runs, evaluations):
    """Replay the first greedy episode per run against its stored outcome."""
    first = {row.run_key: row.result for row in evaluations if row.result.episode == 1}
    rows = []
    for run in runs:
        key = run.run_key
        env = make_env(run.config)
        try:
            state, _ = env.reset(seed=run.seeds.eval_env_seeds[0])
            rng = np.random.RandomState(run.seeds.eval_policy_seeds[0])
            path = [int(state)]
            total = 0.0
            while True:
                action = choose_action(run.q_table, int(state), 0.0, rng)
                state, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                path.append(int(state))
                if terminated or truncated:
                    break
        finally:
            env.close()
        outcome = ("goal" if total == 1 else "hole") if terminated else "timeout"
        if (
            EpisodeResult(
                1, total, len(path) - 1, bool(terminated), bool(truncated), outcome
            )
            != first[key]
        ):
            raise ValueError(f"Replay mismatch for {key}")
        rows.append(
            (
                *_key(key),
                OUTCOMES[outcome],
                len(path) - 1,
                " → ".join(map(str, path)),
            )
        )
    return _table(
        "15.1",
        "Tái hiện episode greedy đầu tiên của từng run",
        (*KEY_COLUMNS, "Kết quả episode", "Tổng số bước", "Chuỗi state đã đi qua"),
        rows,
        "Mở từng quỹ đạo để xem các state theo thứ tự. Hai state liên tiếp giống nhau biểu thị một bước đứng yên.",
        collapsed=True,
    )


ALGORITHMS = {"q_learning": "Q-learning", "sarsa": "SARSA"}
PHASES = {"training": "Training", "greedy": "Greedy evaluation"}
OUTCOMES = {"goal": "Về đích", "hole": "Rơi hố", "timeout": "Hết thời gian"}
KEY_COLUMNS = ("Thuật toán", "Epsilon decay", "Base seed")


def _num(value, digits=2, *, signed=False):
    if not np.isfinite(value):
        raise ValueError("Non-finite E01 metric")
    sign = "+" if signed and value != 0 else ""
    return f"{value:{sign},.{digits}f}".translate(str.maketrans(",.", ".,"))


def _key(key):
    return ALGORITHMS[key.algorithm], key.decay_id, key.base_seed


def _table(number, title, headers, rows, note="", *, collapsed=False):
    """Render a numbered table with an optional expandable detail view."""
    label = escape(f"Bảng {number}. {title}")

    def line(values, header=False):
        if len(values) != len(headers):
            raise ValueError(f"Invalid column count in {number}")
        tag = "th" if header else "td"
        parts = []
        for i, value in enumerate(values):
            content = escape(str(value))
            if number == "15.1" and not header and i == len(headers) - 1:
                content = (
                    '<details class="path">'
                    f"<summary>Xem quỹ đạo</summary>{content}</details>"
                )
            scope = ' scope="col"' if header else ""
            parts.append(f'<{tag}{scope}>{content}</{tag}>')
        return "<tr>" + "".join(parts) + "</tr>"

    body = "".join(line(row) for row in rows)
    caption = (
        ""
        if collapsed
        else f'<caption>{label}</caption>'
    )
    classes = "scroll" if number == "10.1" else "scroll numeric"
    html = (
        f'<div class="{classes}" tabindex="0"><table aria-label="{label}">{caption}'
        f'<thead>{line(headers, True)}</thead><tbody>{body}</tbody></table></div>'
    )
    if note:
        html += f'<p class="foot">{escape(note)}</p>'
    if collapsed:
        return f'<details><summary>{label}</summary>{html}</details>'
    return html


def _groups(summary, phase, count):
    groups = {}
    for row in summary.summaries:
        if row.phase != phase or row.episodes != count:
            continue
        if row.reward_sum != row.goals or row.goals + row.holes + row.timeouts != count:
            raise ValueError("Invalid E01 outcomes")
        k = row.key
        group = groups.setdefault((k.algorithm, k.decay_id), {})
        if k.base_seed in group:
            raise ValueError("Duplicate E01 seed")
        group[k.base_seed] = row
    if set(groups) != {(a, d) for a in ALGORITHMS for d in ("0.999", "0.9999")} or any(
        set(g) != set(range(5)) for g in groups.values()
    ):
        raise ValueError("Incomplete E01 grid")
    return groups


def overview_tables(config, summary):
    groups = _groups(summary, "greedy", config.evaluation_episodes)
    settings = [
        ("Môi trường", config.env_id, "Bản đồ " + config.map_name),
        ("Slippery", str(config.is_slippery), "Áp dụng trong cả hai giai đoạn"),
        ("Learning rate α", config.alpha, "Mức điều chỉnh Q ở mỗi bước"),
        ("Discount factor γ", config.gamma, "Hệ số chiết khấu reward tương lai"),
        ("ε ban đầu", config.epsilon_start, "Xác suất khám phá ở episode đầu"),
        ("ε tối thiểu", config.epsilon_floor, "Ngưỡng dưới trong training"),
        (
            "Epsilon decay",
            " và ".join(map(str, config.decays)),
            "Hệ số nhân sau mỗi episode",
        ),
        (
            "Base seed",
            ", ".join(map(str, config.base_seeds)),
            "Ghép cặp giữa các cấu hình",
        ),
        ("Training", _num(config.training_episodes, 0), "Số episode mỗi run"),
        (
            "Greedy evaluation",
            _num(config.evaluation_episodes, 0),
            "Số episode mỗi Q-table với ε = 0",
        ),
        (
            "Cửa sổ trượt",
            _num(config.window, 0),
            "Số episode tại mỗi điểm trên đường cong học",
        ),
        (
            "Khoảng cách snapshot",
            _num(config.diagnostic_interval, 0),
            "Số episode giữa hai lần lưu Q",
        ),
    ]
    sizes, performance = [], []
    for (algo, decay), group in groups.items():
        n = len(group)
        rates = [100 * r.goals / r.episodes for r in group.values()]
        sizes.append(
            (
                ALGORITHMS[algo],
                decay,
                n,
                _num(n * config.training_episodes, 0),
                _num(n * config.evaluation_episodes, 0),
            )
        )
        performance.append(
            (
                ALGORITHMS[algo],
                decay,
                n,
                _num(np.mean(rates)),
                _num(np.std(rates, ddof=1)),
            )
        )
    common = ("Thuật toán", "Epsilon decay")
    return (
        _table(
            "10.1",
            "Cấu hình thực nghiệm và siêu tham số",
            ("Tham số", "Giá trị", "Ý nghĩa"),
            settings,
        )
        + _table(
            "10.2",
            "Quy mô thực nghiệm theo thuật toán và epsilon decay",
            (
                *common,
                "Số run",
                "Tổng episode training",
                "Tổng episode greedy evaluation",
            ),
            sizes,
        )
        + _table(
            "10.3",
            "Hiệu suất greedy evaluation trên năm seed",
            (
                *common,
                "Số seed",
                "Tỷ lệ về đích trung bình (%)",
                "Độ lệch chuẩn mẫu (điểm %)",
            ),
            performance,
            "Mỗi seed đóng góp một tỷ lệ về đích tính trên 1.000 episode. Độ lệch chuẩn đo mức phân tán giữa năm seed.",
        )
    )


def summary_table(summary, phase, count):
    number, title = {
        "greedy": ("10.4", "Kết quả greedy evaluation theo từng seed"),
        "training": ("10.5", "Thống kê kết quả training theo từng seed"),
    }[phase]
    rows = [
        (
            *_key(r.key),
            _num(r.reward_sum, 0),
            _num(r.reward_sum / count, 4),
            _num(r.goals, 0),
            _num(r.holes, 0),
            _num(r.timeouts, 0),
            _num(r.mean_steps),
        )
        for g in _groups(summary, phase, count).values()
        for r in g.values()
    ]
    return _table(
        number,
        title,
        (
            *KEY_COLUMNS,
            "Tổng reward",
            "Reward trung bình mỗi episode",
            "Số lần về đích",
            "Số lần rơi hố",
            "Số lần hết thời gian",
            "Số bước trung bình",
        ),
        rows,
        f"Mỗi dòng tổng hợp {_num(count, 0)} episode của một run.",
        collapsed=True,
    )


def paired_table(summary, metric):
    number, title, fixed, left, right = {
        "K08": (
            "11.1",
            "So sánh ghép cặp tỷ lệ về đích giữa Q-learning và SARSA",
            "Epsilon decay",
            "Q-learning",
            "SARSA",
        ),
        "K09": (
            "12.1",
            "So sánh ghép cặp tỷ lệ về đích giữa hai cấu hình epsilon decay",
            "Thuật toán",
            "Decay 0.9999",
            "Decay 0.999",
        ),
    }[metric]
    rows = []
    for ((phase, start, end), kind, group), stats in summary.statistics.items():
        if kind == metric:
            rows.append(
                (
                    PHASES[phase],
                    f"{_num(start, 0)}–{_num(end, 0)}",
                    ALGORITHMS.get(group, group),
                    _num(stats["mean"], signed=True),
                    _num(stats["sd"]),
                    stats["positive"],
                    stats["ties"],
                    stats["negative"],
                )
            )
    return _table(
        number,
        title,
        (
            "Giai đoạn",
            "Khoảng episode",
            fixed,
            "Chênh lệch trung bình (điểm %)",
            "Độ lệch chuẩn mẫu (điểm %)",
            f"{left} cao hơn",
            "Bằng nhau",
            f"{right} cao hơn",
        ),
        rows,
        f"Chiều tính là {left} trừ {right}. Ba cột cuối đếm số cặp seed theo dấu của hiệu trước khi làm tròn.",
    )


def seed_table(summary):
    groups = _groups(summary, "greedy", 1000)
    rows = []
    for decay in ("0.999", "0.9999"):
        for seed in range(5):
            q, s = [
                100 * r.goals / r.episodes
                for r in (groups[a, decay][seed] for a in ALGORITHMS)
            ]
            rows.append((decay, seed, _num(q), _num(s), _num(q - s, signed=True)))
    return _table(
        "11.2",
        "Chênh lệch tỷ lệ về đích trong greedy evaluation theo seed",
        (
            "Epsilon decay",
            "Base seed",
            "Q-learning (%)",
            "SARSA (%)",
            "Q-learning trừ SARSA (điểm %)",
        ),
        rows,
        collapsed=True,
    )


def final_window_table(runs, summary, config):
    greedy = _groups(summary, "greedy", config.evaluation_episodes)
    rows = []
    for (algo, decay), group in greedy.items():
        selected = [
            r
            for r in runs
            if (r.run_key.algorithm, r.run_key.decay_id) == (algo, decay)
        ]
        last = [r.history[-1].epsilon_used for r in selected]
        if len(last) != len(group) or not np.allclose(last, last[0]):
            raise ValueError("Inconsistent final epsilon")
        training = np.mean(
            [
                t.result.outcome == "goal"
                for r in selected
                for t in r.history[-config.window :]
            ]
        )
        evaluation = np.mean([r.goals / r.episodes for r in group.values()])
        rows.append(
            (
                ALGORITHMS[algo],
                decay,
                _num(last[0], 4),
                _num(100 * training),
                _num(100 * evaluation),
            )
        )
    return _table(
        "12.2",
        "Giá trị ε cuối training và tỷ lệ về đích theo giai đoạn",
        (
            "Thuật toán",
            "Epsilon decay",
            "ε ở episode cuối",
            f"Training · {config.window} episode cuối (%)",
            "Greedy evaluation (%)",
        ),
        rows,
        "Các tỷ lệ là trung bình trên năm seed. Greedy evaluation dùng Q cuối cố định và ε = 0.",
    )


def risk_table(summary):
    rates, diffs = [], []
    for phase, count in (("training", 20000), ("greedy", 1000)):
        groups = _groups(summary, phase, count)
        for decay in ("0.999", "0.9999"):
            pair = []
            for algo, label in ALGORITHMS.items():
                values = (
                    np.mean(
                        [
                            (r.goals, r.holes, r.timeouts)
                            for r in groups[algo, decay].values()
                        ],
                        axis=0,
                    )
                    * 100
                    / count
                )
                pair.append(values)
                rates.append((PHASES[phase], label, decay, *map(_num, values)))
            delta = pair[0] - pair[1]
            if not np.isclose(delta.sum(), 0):
                raise ValueError("Outcome differences must sum to zero")
            diffs.append((PHASES[phase], decay, *(_num(x, signed=True) for x in delta)))
    return _table(
        "13.1",
        "Phân bố kết quả episode trong training và greedy evaluation",
        (
            "Giai đoạn",
            "Thuật toán",
            "Epsilon decay",
            "Tỷ lệ về đích (%)",
            "Tỷ lệ rơi hố (%)",
            "Tỷ lệ hết thời gian (%)",
        ),
        rates,
        "Trung bình trên năm seed. Tổng ba tỷ lệ bằng 100% trước khi làm tròn.",
    ) + _table(
        "13.2",
        "Chênh lệch tỷ lệ kết quả giữa Q-learning và SARSA",
        (
            "Giai đoạn",
            "Epsilon decay",
            "Về đích (điểm %)",
            "Rơi hố (điểm %)",
            "Hết thời gian (điểm %)",
        ),
        diffs,
        "Mỗi hiệu lấy tỷ lệ của Q-learning trừ tỷ lệ của SARSA. Giá trị âm ở cột rơi hố nghĩa là Q-learning ít rơi hố hơn.",
    )


def diagnostics_table(runs, environment):
    total = (
        sum(cell in "SF" for row in environment.map_rows for cell in row)
        * environment.n_actions
    )
    rows = []
    for run in runs:
        d = run.q_diagnostics[-1]
        rows.append(
            (
                *_key(run.run_key),
                d.distinct_pairs,
                _num(100 * d.distinct_pairs / total),
                _num(d.max_abs_delta, 4),
            )
        )
    return _table(
        "14.1",
        "Độ phủ state–action và mức biến động Q-table",
        (
            *KEY_COLUMNS,
            "Số cặp state–action đã truy cập",
            "Độ phủ (%)",
            "Mức thay đổi Q lớn nhất tại mốc cuối",
        ),
        rows,
        f"Mẫu số là {total} cặp có thể thực hiện. Mức thay đổi Q so sánh hai snapshot cuối.",
        collapsed=True,
    )


@mpl.rc_context()
def report_figures(runs, greedy):
    """Render the six figures for the verified 20-run session."""
    blue, orange, ink, sub, gray = "#166B87", "#B85326", "#142F43", "#536D7B", "#DFE9EC"
    colors = [blue, blue, orange, orange]
    labels = [
        "Q-learning    0.999",
        "Q-learning    0.9999",
        "SARSA    0.999",
        "SARSA    0.9999",
    ]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": ink,
            "axes.labelcolor": sub,
            "ytick.color": ink,
            "xtick.color": sub,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )

    curves = []
    scores = np.zeros((4, 5, 3))
    delta = np.zeros((4, 5, 20))
    rates = {}
    for run in runs:
        k = run.run_key
        i = 2 * ("q_learning", "sarsa").index(k.algorithm) + ("0.999", "0.9999").index(
            k.decay_id
        )
        s = k.base_seed
        row = greedy[k]
        scores[i, s] = (
            100 * np.array([row.goals, row.holes, row.timeouts]) / row.episodes
        )
        delta[i, s] = [d.max_abs_delta for d in run.q_diagnostics]
        curve = summarize(run.history, 500)
        curves.append(curve)
        rates[i, s] = curve.win_rates
        for end in (500, 10250, 20000):
            if (
                curve.win_rates[end - 500]
                != sum(t.result.outcome == "goal" for t in run.history[end - 500 : end])
                / 500
            ):
                raise ValueError(f"Invalid rolling window {k} at {end}")
    mu = scores.mean(1)
    sd = scores.std(1, ddof=1)
    figures = {}

    titles = [
        "So sánh tỷ lệ về đích của các chính sách sau training",
        "So sánh đường cong học của Q-learning và SARSA",
        "Chênh lệch tỷ lệ về đích giữa Q-learning và SARSA theo seed",
        "Ảnh hưởng của epsilon decay đến đường cong học",
        "Phân bố kết quả episode trong greedy evaluation",
        "Mức thay đổi tuyệt đối lớn nhất của Q-table trong quá trình training",
        "Trực quan hóa chính sách đã học và giá trị Q trên FrozenLake",
    ]

    def number(x, n=2):
        return f"{x:.{n}f}".replace(".", ",")

    def start(n, subtitle, foot, fig=None):
        f = fig if fig is not None else plt.figure()
        f.set_layout_engine(None)
        f.set_size_inches(13.6, 7.65)
        f.suptitle("")
        f.set_facecolor("white")
        f.text(
            0.052,
            0.923,
            f"HÌNH {n}    /    7      •      N{[10, 11, 11, 12, 13, 14][n - 1]}",
            size=11,
            color=blue,
            weight="bold",
        )
        f.text(
            0.948,
            0.923,
            "E01     /     FrozenLake-v1     ·     4 × 4     ·     Slippery ON",
            size=11,
            color=sub,
            ha="right",
        )
        f.text(0.052, 0.838, titles[n - 1], size=19 if n == 6 else 20, weight="bold")
        f.text(0.052, 0.775, subtitle, color=sub, size=12)
        f.add_artist(
            Line2D([0.052, 0.948], [0.094, 0.094], color=gray, transform=f.transFigure)
        )
        f.text(0.052, 0.042, foot, color=sub, size=11)
        return f

    def save(f, n):
        figures[n] = f
        plt.close(f)

    def grid(ax, axis="y"):
        ax.set_axisbelow(True)
        ax.grid(False)
        ax.grid(axis=axis, color=gray, lw=0.85)
        ax.tick_params(pad=7, labelsize=11)

    def bars(f, right):
        a = f.add_axes([0.23, 0.215, right - 0.23, 0.435])
        grid(a, "x")
        a.set_yticks(range(4), labels)
        a.set_ylim(3.5, -0.5)
        a.xaxis.set_major_formatter(PercentFormatter(100, 0))
        f.text(
            0.06, 0.673, "Thuật toán    /    Decay", weight="bold", size=11, color=sub
        )
        return a

    f = start(
        1,
        "Greedy evaluation   ·   1.000 episode trên mỗi Q-table   ·   5 seed cho mỗi cấu hình",
        "Chấm nhạt biểu diễn từng seed. Chấm đậm và thanh ngang biểu diễn trung bình ± 1 độ lệch chuẩn mẫu giữa các seed.",
    )
    a = bars(f, 0.747)
    a.set(xlim=(39, 82), xlabel="Tỷ lệ về đích (%)")
    f.text(0.77, 0.673, "Trung bình ± SD (điểm %)", size=11, weight="bold", color=sub)
    for i, c in enumerate(colors):
        a.scatter(
            scores[i, :, 0], i + np.linspace(-0.19, 0.19, 5), color=c, alpha=0.4, s=48
        )
        a.errorbar(
            mu[i, 0], i, xerr=sd[i, 0], color=c, lw=2.3, capsize=6, fmt="o", ms=9
        )
        a.text(
            84,
            i,
            f"{number(mu[i, 0])}%  ±  {number(sd[i, 0])}",
            color=c,
            weight="bold",
            va="center",
        )
    save(f, 1)
    for n, fig in [
        (2, plot_learning_curves(curves, 0.999)),
        (4, plot_decay_comparison(curves)),
    ]:
        f = start(
            n,
            "Training   ·   Epsilon decay = 0.999   ·   5 seed cho mỗi thuật toán"
            if n == 2
            else "Training   ·   So sánh hai lịch giảm ε trên cùng 5 seed cho từng thuật toán",
            "Mỗi điểm lấy trung bình trên 5 seed sau khi tính tỷ lệ về đích trong 500 episode gần nhất. Dải màu biểu diễn ±1 SD mẫu.",
            fig,
        )
        for j, a in enumerate(f.axes):
            a.set_position(
                [0.129, 0.217, 0.794, 0.445]
                if n == 2
                else [0.119 + j * 0.452, 0.217, 0.377, 0.378]
            )
            a.set_title(
                "" if n == 2 else ["Q-learning", "SARSA"][j],
                weight="bold",
                size=14,
                color=[blue, orange][j],
                pad=11,
            )
            a.set(xlim=(0, 20000), ylim=(0, 0.8), xlabel="Training episode", ylabel="")
            a.set_xticks(
                [0, 5000, 10000, 15000, 20000],
                ["0", "5.000", "10.000", "15.000", "20.000"],
            )
            a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
            a.yaxis.set_major_formatter(PercentFormatter(1, 0))
            grid(a)
            if j == 0:
                a.set_ylabel("Tỷ lệ về đích trung bình trượt (%)", size=11, labelpad=9)
            for k, line in enumerate(a.lines):
                idx = 2 * k if n == 2 else j * 2 + k
                y = np.array([rates[idx, s] for s in range(5)])
                if y.shape != (5, 19501) or not np.allclose(
                    line.get_ydata(), y.mean(0)
                ):
                    raise ValueError("Invalid E01 learning curve")
                c = colors[idx]
                line.set(
                    color=c, linestyle="--" if n == 4 and k else "-", linewidth=1.6
                )
                a.collections[k].set_facecolor(c)
                a.collections[k].set_alpha(0.12)
            a.get_legend().remove()
        handles = (
            f.axes[0].lines
            if n == 2
            else [Line2D([], [], ls=l, c=ink, lw=2) for l in ["-", "--"]]
        )
        f.legend(
            handles,
            ["Q-learning", "SARSA"] if n == 2 else ["Decay 0.999", "Decay 0.9999"],
            loc="center",
            bbox_to_anchor=(0.5, 0.711),
            ncol=2,
            frameon=False,
        )
        save(f, n)
    f = start(
        3,
        "Greedy evaluation   ·   Chênh lệch = tỷ lệ về đích của Q-learning trừ tỷ lệ về đích của SARSA",
        "Giá trị âm nghiêng về SARSA, giá trị dương nghiêng về Q-learning. Mỗi cặp dùng cùng base seed và cùng epsilon decay.",
    )
    for j, d in enumerate(["0.999", "0.9999"]):
        a = f.add_axes([0.116 + j * 0.465, 0.228, 0.353, 0.385])
        grid(a, "x")
        a.set_yticks(range(5), [f"Seed {s}" for s in range(5)])
        a.set_ylim(4.5, -0.5)
        a.set_xlim(-36, 7)
        a.set_xticks([-30, -20, -10, 0, 5])
        a.axvline(0, color=sub, lw=1)
        diff = scores[j, :, 0] - scores[j + 2, :, 0]
        a.set_title(
            f"Decay {d}    ·    Trung bình {number(diff.mean())}",
            size=13,
            pad=17,
            weight="bold",
        )
        for i, v in enumerate(diff):
            c = orange if v < 0 else blue if v else sub
            a.barh(i, v, height=0.45, color=c)
            a.scatter(v, i, color=c, s=28)
            a.text(
                v + (-0.65 if v < 0 else 0.65),
                i,
                ("0" if v == 0 else f"{v:+.1f}".replace(".", ",")),
                ha="right" if v < 0 else "left",
                va="center",
                color=c,
                weight="bold",
                size=11,
            )
    f.text(0.52, 0.13, "Chênh lệch tỷ lệ về đích (điểm phần trăm)", ha="center")
    save(f, 3)
    f = start(
        5,
        "Greedy evaluation   ·   5.000 episode cho mỗi cấu hình, chia đều cho 5 seed",
        "Ba kết quả loại trừ nhau. Tổng tỷ lệ về đích, rơi hố và hết thời gian của mỗi cấu hình bằng 100% trước khi làm tròn.",
    )
    a = bars(f, 0.935)
    a.set(xlim=(0, 100), xlabel="Tỷ lệ episode (%)")
    for j, (name, c) in enumerate(
        zip(["Về đích", "Rơi hố", "Hết thời gian"], ["#127568", "#B74B33", "#EEC875"])
    ):
        left = mu[:, :j].sum(1)
        a.barh(range(4), mu[:, j], left=left, color=c, height=0.6, label=name)
        for i in range(4):
            a.text(
                left[i] + mu[i, j] / 2,
                i,
                number(mu[i, j]),
                ha="center",
                va="center",
                size=10,
                weight="bold",
                color="white" if j < 2 else ink,
            )
    a.legend(ncol=3, loc="center", bbox_to_anchor=(0.5, 1.12), frameon=False)
    save(f, 5)
    f = start(
        6,
        "Training   ·   Khoảng cách giữa hai snapshot là 1.000 episode   ·   5 seed cho mỗi cấu hình",
        "Mỗi mốc là trung bình của 5 mức thay đổi lớn nhất, tính riêng trên từng seed. Mốc đầu so với Q-table khởi tạo bằng 0.",
    )
    a = f.add_axes([0.128, 0.215, 0.8, 0.421])
    grid(a)
    a.set(
        xlabel="Training episode",
        ylabel="Mức thay đổi Q lớn nhất (ΔQ)",
        xlim=(800, 20200),
        ylim=(0, 0.7),
    )
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, p: number(v, 1)))
    a.set_xticks(
        [1000, 5000, 10000, 15000, 20000],
        ["1.000", "5.000", "10.000", "15.000", "20.000"],
    )
    for i, c in enumerate(colors):
        a.plot(
            np.arange(1, 21) * 1000,
            delta[i].mean(0),
            ["-o", "--s"][i % 2],
            ms=4,
            lw=2,
            color=c,
            label=labels[i].replace("    ", " · d = "),
        )
    a.legend(
        ncol=4, loc="center", bbox_to_anchor=(0.5, 1.162), fontsize=11, frameon=False
    )
    save(f, 6)
    return dict(sorted(figures.items()))

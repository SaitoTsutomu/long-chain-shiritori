from collections import defaultdict

from pulp import HiGHS, LpBinary, LpMaximize, LpProblem, lpSum, value

NAMES = [
    "フシギダネ",
    "フシギソウ",
    "フシギバナ",
    "ヒトカゲ",
    "リザード",
    "リザードン",
    "ゼニガメ",
    "カメール",
    "カメックス",
    "キャタピー",
    "トランセル",
    "バタフリー",
    "ビードル",
    "コクーン",
    "スピアー",
    "ポッポ",
    "ピジョン",
    "ピジョット",
    "コラッタ",
    "ラッタ",
    "オニスズメ",
    "オニドリル",
    "アーボ",
    "アーボック",
    "ピカチュウ",
    "ライチュウ",
    "サンド",
    "サンドパン",
    "ニドラン♀",
    "ニドリーナ",
    "ニドクイン",
    "ニドラン♂",
    "ニドリーノ",
    "ニドキング",
    "ピッピ",
    "ピクシー",
    "ロコン",
    "キュウコン",
    "プリン",
    "プクリン",
    "ズバット",
    "ゴルバット",
    "ナゾノクサ",
    "クサイハナ",
    "ラフレシア",
    "パラス",
    "パラセクト",
    "コンパン",
    "モルフォン",
    "ディグダ",
    "ダグトリオ",
    "ニャース",
    "ペルシアン",
    "コダック",
    "ゴルダック",
    "マンキー",
    "オコリザル",
    "ガーディ",
    "ウインディ",
    "ニョロモ",
    "ニョロゾ",
    "ニョロボン",
    "ケーシィ",
    "ユンゲラー",
    "フーディン",
    "ワンリキー",
    "ゴーリキー",
    "カイリキー",
    "マダツボミ",
    "ウツドン",
    "ウツボット",
    "メノクラゲ",
    "ドククラゲ",
    "イシツブテ",
    "ゴローン",
    "ゴローニャ",
    "ポニータ",
    "ギャロップ",
    "ヤドン",
    "ヤドラン",
    "コイル",
    "レアコイル",
    "カモネギ",
    "ドードー",
    "ドードリオ",
    "パウワウ",
    "ジュゴン",
    "ベトベター",
    "ベトベトン",
    "シェルダー",
    "パルシェン",
    "ゴース",
    "ゴースト",
    "ゲンガー",
    "イワーク",
    "スリープ",
    "スリーパー",
    "クラブ",
    "キングラー",
    "ビリリダマ",
    "マルマイン",
    "タマタマ",
    "ナッシー",
    "カラカラ",
    "ガラガラ",
    "サワムラー",
    "エビワラー",
    "ベロリンガ",
    "ドガース",
    "マタドガス",
    "サイホーン",
    "サイドン",
    "ラッキー",
    "モンジャラ",
    "ガルーラ",
    "タッツー",
    "シードラ",
    "トサキント",
    "アズマオウ",
    "ヒトデマン",
    "スターミー",
    "バリヤード",
    "ストライク",
    "ルージュラ",
    "エレブー",
    "ブーバー",
    "カイロス",
    "ケンタロス",
    "コイキング",
    "ギャラドス",
    "ラプラス",
    "メタモン",
    "イーブイ",
    "シャワーズ",
    "サンダース",
    "ブースター",
    "ポリゴン",
    "オムナイト",
    "オムスター",
    "カブト",
    "カブトプス",
    "プテラ",
    "カビゴン",
    "フリーザー",
    "サンダー",
    "ファイヤー",
    "ミニリュウ",
    "ハクリュー",
    "カイリュー",
    "ミュウツー",
    "ミュウ",
]


def normalize_char(char: str) -> str:
    small_to_large = {
        "ァ": "ア",
        "ィ": "イ",
        "ゥ": "ウ",
        "ェ": "エ",
        "ォ": "オ",
        "ャ": "ヤ",
        "ュ": "ユ",
        "ョ": "ヨ",
        "ッ": "ツ",
        "ヮ": "ワ",
    }
    return small_to_large.get(char, char)


def get_last_char(name: str) -> str:
    last = name[-1]
    if (last in {"ー", "♀", "♂"}) and len(name) >= 2:
        last = name[-2]
    return normalize_char(last)


def get_first_char(name: str) -> str:
    return normalize_char(name[0])


def solve_longest_shiritori(names: list[str]):  # ruff: ignore[complex-structure, too-many-locals]
    pokemons = [
        {"name": name, "head": get_first_char(name), "tail": get_last_char(name)}
        for name in names
    ]

    n = len(pokemons)
    indices = range(n)
    chars = sorted({p["head"] for p in pokemons} | {p["tail"] for p in pokemons})

    in_edges = defaultdict(list)
    out_edges = defaultdict(list)
    for i, p in enumerate(pokemons):
        out_edges[p["head"]].append(i)
        in_edges[p["tail"]].append(i)

    # モデル
    m = LpProblem(sense=LpMaximize)

    x = {i: m.add_variable(f"x_{i}", cat=LpBinary) for i in indices}
    s = {c: m.add_variable(f"s_{idx}", cat=LpBinary) for idx, c in enumerate(chars)}
    t = {c: m.add_variable(f"t_{idx}", cat=LpBinary) for idx, c in enumerate(chars)}
    f = {i: m.add_variable(f"f_{i}", lowBound=0) for i in indices}
    f_start = {
        c: m.add_variable(f"f_start_{idx}", lowBound=0) for idx, c in enumerate(chars)
    }

    # 目的関数(使用するポケモン数の最大化).
    m.setObjective(lpSum(x[i] for i in indices))

    # 始点と終点はそれぞれ1文字のみ
    m += lpSum(s[c] for c in chars) == 1
    m += lpSum(t[c] for c in chars) == 1

    # 各文字の次数制約および連結性(単一品種フロー)制約
    for c in chars:
        m += (
            s[c] + lpSum(x[i] for i in in_edges[c])
            == lpSum(x[i] for i in out_edges[c]) + t[c]
        )
        m += f_start[c] <= n * s[c]
        m += f_start[c] + lpSum(f[i] for i in in_edges[c]) == lpSum(
            f[i] + x[i] for i in out_edges[c]
        )

    for i in indices:
        m += f[i] <= n * x[i]

    # 求解
    stats = m.solve(HiGHS(msg=False))
    print("Status:", stats.status_str)

    if not stats.has_solution:
        print("解が見つかりませんでした。")
        return

    print("Max Length:", round(value(m.objective)))

    # Hierholzerのアルゴリズムで順序を復元
    start_char = next(c for c in chars if value(s[c]) > 0.5)
    adj = defaultdict(list)
    for i in indices:
        if value(x[i]) > 0.5:
            adj[pokemons[i]["head"]].append(i)

    stack = [(start_char, None)]
    route_indices = []
    while stack:
        curr_char, used_idx = stack[-1]
        if adj[curr_char]:
            nxt_idx = adj[curr_char].pop()
            nxt_tail = pokemons[nxt_idx]["tail"]
            stack.append((nxt_tail, nxt_idx))
        else:
            stack.pop()
            if used_idx is not None:
                route_indices.append(used_idx)

    route_indices.reverse()

    print("\n--- 最長しりとりルート ---")
    for step, idx in enumerate(route_indices, start=1):
        p = pokemons[idx]
        print(f"{step:3d}: {p['name']} ({p['head']} -> {p['tail']})")


if __name__ == "__main__":
    solve_longest_shiritori(NAMES)

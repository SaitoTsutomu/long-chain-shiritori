"""ポケモン151匹の最長しりとりを数理最適化で求める"""

from collections import defaultdict
from functools import cache
from typing import TYPE_CHECKING

from pulp import HiGHS, LpBinary, LpMaximize, LpProblem, lpSum, value

if TYPE_CHECKING:
    from collections.abc import Iterator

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


@cache
def normalize_char(char: str) -> str:
    """文字の正規化"""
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
    """しりとりで使う末尾文字の取得(「ー」「♀」「♂」は、その1つ前の文字)"""
    last = name[-1]
    if (last in {"ー", "♀", "♂"}) and len(name) >= 2:
        last = name[-2]
    return normalize_char(last)


def get_first_char(name: str) -> str:
    """しりとりで使う先頭文字の取得"""
    return normalize_char(name[0])


def solve_longest_shiritori(pokemons: list[dict[str, str]]) -> Iterator[int]:
    """最長しりとりを混合整数最適化で求める

    文字を頂点、ポケモンを「先頭文字 -> 末尾文字」の有向辺とし、辺数を最大化する。

    :param pokemons: "name", "head", "tail"をキーに持つポケモンのリスト
    :return: しりとり順に並んだポケモンのインデックス
    """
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

    # 変数(文字を頂点、ポケモンを「先頭文字 -> 末尾文字」の有向辺とみなす)
    x = m.add_variable_dict("x", indices, cat=LpBinary)  # ポケモンiを使うかどうか
    s = m.add_variable_dict("s", chars, cat=LpBinary)  # 文字cが始点かどうか
    t = m.add_variable_dict("t", chars, cat=LpBinary)  # 文字cが終点かどうか
    f = m.add_variable_dict("f", indices, lowBound=0)  # ポケモンiの辺を流れるフロー
    # 始点の文字cに流し込むフロー
    f_start = m.add_variable_dict("f_start", chars, lowBound=0)

    # 目的関数(使用するポケモン数の最大化).
    m.setObjective(lpSum(x[i] for i in indices))

    # 始点と終点はそれぞれ1文字のみ
    m += lpSum(s[c] for c in chars) == 1
    m += lpSum(t[c] for c in chars) == 1

    # 各文字の次数制約および連結性(単一品種フロー)制約
    for c in chars:
        # 入る辺の数 + 始点 = 出る辺の数 + 終点
        m += (
            s[c] + lpSum(x[i] for i in in_edges[c])
            == lpSum(x[i] for i in out_edges[c]) + t[c]
        )
        # フローは始点の文字からのみ流し込める
        m += f_start[c] <= n * s[c]
        # フロー保存(使う辺ごとに1ずつ消費される。始点から到達できない閉路を排除する)
        m += f_start[c] + lpSum(f[i] for i in in_edges[c]) == lpSum(
            f[i] + x[i] for i in out_edges[c]
        )

    # フローは使うポケモンの辺にのみ流せる
    for i in indices:
        m += f[i] <= n * x[i]

    # 求解
    stats = m.solve(HiGHS(msg=False))
    if not stats.has_solution:
        raise RuntimeError("解が見つかりませんでした。")

    start_char = next(c for c in chars if value(s[c]) > 0.5)  # 始点の文字
    used_indices = [i for i in indices if value(x[i]) > 0.5]  # ポケモンのインデックス
    return restore_route(pokemons, used_indices, start_char)


def restore_route(
    pokemons: list[dict[str, str]],
    used_indices: list[int],
    start_char: str,
) -> Iterator[int]:
    """Hierholzerのアルゴリズムでしりとりの順序を復元する"""
    adj = defaultdict(list)
    for i in used_indices:
        adj[pokemons[i]["head"]].append(i)

    stack = [(start_char, None)]
    route_indices: list[int] = []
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
    return reversed(route_indices)


if __name__ == "__main__":
    pokemons = [
        {"name": name, "head": get_first_char(name), "tail": get_last_char(name)}
        for name in NAMES
    ]
    route_indices = solve_longest_shiritori(pokemons)
    print("\n--- 最長しりとりルート ---")
    for step, idx in enumerate(route_indices, start=1):
        p = pokemons[idx]
        print(f"{step:3d}: {p['name']} ({p['head']} -> {p['tail']})")

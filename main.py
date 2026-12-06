
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from pylatexenc.latexwalker import (
    LatexWalker,
    LatexMacroNode,
    LatexGroupNode,
    LatexEnvironmentNode,
    LatexCommentNode,
    LatexSpecialsNode,
    LatexCharsNode,
)
from pylatexenc.macrospec import (
    MacroSpec,
    EnvironmentSpec,
)


# ============================================================
# 1. 配置
# ============================================================

INPUT_DIR = "./data/cleaned_formulas"
OUTPUT_DIR = "./data/cleaned_formulas_clean"

WORKERS = 6
FORMULA_COL = "latex_formula"

ROW_GROUP_SIZE = 2048
COMPRESSION = "zstd"


# ============================================================
# 2. LaTeX 解析器配置
# ============================================================

OUTER_ENVS = {
    "align", "align*",
    "equation", "equation*",
    "gather", "gather*",
    "multline", "multline*",
    "flalign", "flalign*",
    "alignat", "alignat*",
    "displaymath", "math",
    "eqnarray", "eqnarray*",
}

SINGLE_ARG = {
    "sqrt", "bar", "hat", "tilde", "vec",
    "dot", "ddot", "underline", "overline",
    "widehat", "widetilde",
    "overrightarrow", "overleftarrow",
    "mathbf", "mathrm", "mathit", "mathsf",
    "mathtt", "boldsymbol", "mathbb",
    "mathcal", "mathfrak", "mathnormal",
    "text", "textnormal", "textrm", "textbf",
    "textit", "textsf", "texttt", "mbox",
    "operatorname",
}

DOUBLE_ARG = {
    "frac", "dfrac", "tfrac", "cfrac",
    "binom", "tbinom", "dbinom",
    "overset", "underset",
}

TEXT_COMMANDS = {
    "text", "textnormal", "textrm",
    "textbf", "textit", "textsf",
    "texttt", "mbox",
}

NORMALIZE_MAP = {
    "dfrac": "frac",
    "tfrac": "frac",
    "cfrac": "frac",

    "leqslant": "leq",
    "leqq": "leq",
    "le": "leq",

    "geqslant": "geq",
    "geqq": "geq",
    "ge": "geq",

    "neq": "ne",
}

REMOVE_COMMANDS = {
    "nonumber",
    "notag",
    "linebreak",
    "nolinebreak",
}

REMOVE_SPACING = {
    "quad", "qquad",
    "enspace", "thinspace",
    "negthinspace", "negmedspace",
    "negthickspace", "medspace",
    "thickspace",
    "hspace", "hspace*",
    "vspace", "vspace*",
    "kern", "mkern", "hskip", "vskip", "mskip",
}

SPACING_SPECIALS = {
    r"\ ",
    r"\,",
    r"\;",
    r"\:",
    r"\!",
    r"\~",
}


# ============================================================
# 3. LaTeX 上下文
# ============================================================

def build_context():
    """构造包含常见数学命令和环境的解析上下文。"""

    from pylatexenc.latexwalker import get_default_latex_context_db

    context = get_default_latex_context_db()

    macros = []

    for name in SINGLE_ARG:
        if name == "sqrt":
            macros.append(MacroSpec(name, "[{"))
        else:
            macros.append(MacroSpec(name, "{"))

    for name in DOUBLE_ARG:
        macros.append(MacroSpec(name, "{{"))

    macros.extend([
        MacroSpec("hspace", "{"),
        MacroSpec("vspace", "{"),
        MacroSpec("kern", "{"),
        MacroSpec("mkern", "{"),
        MacroSpec("hskip", "{"),
        MacroSpec("vskip", "{"),
        MacroSpec("mskip", "{"),
        MacroSpec("label", "{"),
        MacroSpec("tag", "{"),
    ])

    environments = [
        EnvironmentSpec(name)
        for name in OUTER_ENVS
    ]

    context.add_context_category(
        "formula_normalizer",
        macros=macros,
        environments=environments,
        prepend=True,
    )

    return context


LATEX_CONTEXT = build_context()


def parse_latex(latex):
    """使用 LatexWalker 生成 AST。"""

    walker = LatexWalker(
        latex,
        latex_context=LATEX_CONTEXT,
        tolerant_parsing=True,
        strict_braces=False,
    )

    nodes, _, _ = walker.get_latex_nodes(pos=0)

    return nodes


def iter_nodes(nodes):
    """递归遍历 AST。"""

    for node in nodes:
        yield node

        children = []

        nodelist = getattr(node, "nodelist", None)
        if nodelist:
            children.extend(nodelist)

        nodeargs = getattr(node, "nodeargs", None)
        if nodeargs:
            children.extend(nodeargs)

        nodeoptarg = getattr(node, "nodeoptarg", None)
        if nodeoptarg is not None:
            children.append(nodeoptarg)

        if children:
            yield from iter_nodes(children)


def node_end(node):
    return node.pos + node.len


def apply_edits(latex, edits):
    """
    从后往前应用修改，避免前面的修改影响后续位置。

    edits: [(start, end, replacement), ...]
    """

    edits.sort(key=lambda x: (x[0], x[1]), reverse=True)

    last_start = len(latex) + 1

    for start, end, replacement in edits:

        if end > last_start:
            continue

        latex = latex[:start] + replacement + latex[end:]
        last_start = start

    return latex


# ============================================================
# 4. 删除外层环境
# ============================================================

def strip_outer_env(latex):

    while True:

        try:
            nodes = parse_latex(latex)
        except Exception:
            return latex

        meaningful = [
            n for n in nodes
            if not isinstance(n, LatexCommentNode)
            and latex[n.pos:node_end(n)].strip()
        ]

        if len(meaningful) != 1:
            return latex.strip()

        node = meaningful[0]

        if not isinstance(node, LatexEnvironmentNode):
            return latex.strip()

        if node.environmentname not in OUTER_ENVS:
            return latex.strip()

        body_nodes = getattr(node, "nodelist", [])

        latex = "".join(
            latex[n.pos:node_end(n)]
            for n in body_nodes
        ).strip()


# ============================================================
# 5. 补全缺失参数括号
# ============================================================

def add_missing_braces(latex):
    r"""
    修复常见命令缺少 {} 的问题。

    \frac12       -> \frac{1}{2}
    \frac 1 2     -> \frac{1}{2}
    \frac ab      -> \frac{a}{b}
    \frac{a}b     -> \frac{a}{b}
    \sqrt2        -> \sqrt{2}
    """

    tokens = tokenize_for_braces(latex)
    result = []
    i = 0

    double_commands = {
        "frac", "dfrac", "tfrac", "cfrac",
        "binom", "tbinom", "dbinom",
        "overset", "underset",
    }

    single_commands = {
        "sqrt", "bar", "hat", "tilde", "vec",
        "dot", "ddot", "underline", "overline",
        "widehat", "widetilde",
        "mathbf", "mathrm", "mathit", "mathsf",
        "mathtt", "boldsymbol", "mathbb",
        "mathcal", "mathfrak", "mathnormal",
        "text", "textbf", "textit", "textrm",
    }

    while i < len(tokens):

        kind, value = tokens[i]

        if kind != "COMMAND":
            result.append(value)
            i += 1
            continue

        name = value[1:]

        if name not in double_commands and name not in single_commands:
            result.append(value)
            i += 1
            continue

        result.append(value)
        i += 1

        count = 2 if name in double_commands else 1

        if name == "sqrt" and i < len(tokens) and tokens[i][1] == "[":
            optional, i = read_bracket_tokens(tokens, i)
            result.append(optional)

        for _ in range(count):

            while i < len(tokens) and tokens[i][0] == "SPACE":
                i += 1

            if i >= len(tokens):
                break

            if tokens[i][0] == "LBRACE":
                group, i = read_brace_tokens(tokens, i)
                result.append(group)
                continue

            if tokens[i][0] == "CHAR":
                atom = tokens[i][1]
                result.append("{" + atom + "}")
                i += 1
                continue

            if tokens[i][0] == "COMMAND":
                atom = tokens[i][1]
                result.append("{" + atom + "}")
                i += 1
                continue

            result.append("{" + tokens[i][1] + "}")
            i += 1

    return "".join(result)


def tokenize_for_braces(latex):

    import re

    pattern = re.compile(
        r"(\\\\|\\[a-zA-Z@]+\*?|\\.|[{}]|\s+|.)",
        re.DOTALL,
    )

    tokens = []

    for match in pattern.finditer(latex):
        value = match.group()

        if value.isspace():
            kind = "SPACE"
        elif value == "{":
            kind = "LBRACE"
        elif value == "}":
            kind = "RBRACE"
        elif value.startswith("\\"):
            kind = "COMMAND"
        else:
            kind = "CHAR"

        tokens.append((kind, value))

    return tokens


def read_brace_tokens(tokens, pos):

    depth = 0
    result = []

    while pos < len(tokens):

        kind, value = tokens[pos]
        result.append(value)

        if kind == "LBRACE":
            depth += 1

        elif kind == "RBRACE":
            depth -= 1

            if depth == 0:
                return "".join(result), pos + 1

        pos += 1

    return "".join(result), pos


def read_bracket_tokens(tokens, pos):

    depth = 0
    result = []

    while pos < len(tokens):

        kind, value = tokens[pos]
        result.append(value)

        if value == "[":
            depth += 1

        elif value == "]":
            depth -= 1

            if depth == 0:
                return "".join(result), pos + 1

        pos += 1

    return "".join(result), pos


# ============================================================
# 6. 命令归一化和无意义命令删除
# ============================================================

def normalize_commands(latex):

    try:
        nodes = parse_latex(latex)
    except Exception:
        return latex

    edits = []

    for node in iter_nodes(nodes):

        if isinstance(node, LatexMacroNode):

            name = node.macroname

            if name in REMOVE_COMMANDS:
                edits.append((
                    node.pos,
                    node_end(node),
                    "",
                ))
                continue

            if name in ("label", "tag"):
                edits.append((
                    node.pos,
                    node_end(node),
                    "",
                ))
                continue

            if name in NORMALIZE_MAP:

                replacement = "\\" + NORMALIZE_MAP[name]

                edits.append((
                    node.pos,
                    node.pos + len("\\" + name),
                    replacement,
                ))

        elif isinstance(node, LatexSpecialsNode):

            value = getattr(node, "specials_chars", "")

            if value in SPACING_SPECIALS:
                edits.append((
                    node.pos,
                    node_end(node),
                    "",
                ))

    return apply_edits(latex, edits)


# ============================================================
# 7. 删除数学间距命令
# ============================================================

def remove_spacing_commands(latex):

    try:
        nodes = parse_latex(latex)
    except Exception:
        return latex

    edits = []

    for node in iter_nodes(nodes):

        if not isinstance(node, LatexMacroNode):
            continue

        if node.macroname not in REMOVE_SPACING:
            continue

        edits.append((
            node.pos,
            node_end(node),
            "",
        ))

    return apply_edits(latex, edits)


# ============================================================
# 8. 删除所有普通空白
# ============================================================


def remove_whitespace(latex):
    """
    基于 pylatexenc AST 删除普通空白。

    规则：
    1. 删除普通空格、Tab、换行等空白。
    2. 删除 \\text{}、\\mathrm{} 等参数内部的空白。
    3. 保留 LaTeX 控制词边界。
    4. 控制词后面紧跟字母时，保留一个空格。
       例如：\\pi n -> \\pi n
    5. 保留 \\、\\{、\\} 等控制符。
    6. 不重新序列化 AST，直接修改原始字符串。
    7. 不使用正则表达式。
    """

    try:
        nodes = parse_latex(latex)
    except Exception:
        return latex

    edits = []

    def is_control_word(node):
        """判断是否为 LaTeX 字母控制词。"""

        if not isinstance(node, LatexMacroNode):
            return False

        name = getattr(node, "macroname", "")

        if not name:
            return False

        return all(
            ("a" <= c <= "z")
            or ("A" <= c <= "Z")
            or c == "@"
            for c in name
        )

    def process_nodes(node_list):

        for index, node in enumerate(node_list):

            # ================================================
            # 1. 普通字符节点
            # ================================================

            if isinstance(node, LatexCharsNode):

                start = node.pos
                end = node_end(node)

                original = latex[start:end]

                replacement = "".join(
                    ch for ch in original
                    if not ch.isspace()
                )

                # 处理控制词与后续字母之间的空白
                if (
                    index > 0
                    and original
                    and original[0].isspace()
                    and replacement
                    and replacement[0].isascii()
                    and replacement[0].isalpha()
                ):

                    previous = node_list[index - 1]

                    if is_control_word(previous):
                        replacement = " " + replacement

                if original != replacement:
                    edits.append((
                        start,
                        end,
                        replacement,
                    ))

            # ================================================
            # 2. 宏命令节点
            # ================================================

            elif isinstance(node, LatexMacroNode):

                post_space = getattr(
                    node,
                    "macro_post_space",
                    "",
                ) or ""

                if not post_space:
                    pass

                else:
                    name = node.macroname

                    space_start = (
                        node.pos + 1 + len(name)
                    )

                    space_end = (
                        space_start + len(post_space)
                    )

                    original = latex[
                        space_start:space_end
                    ]

                    if (
                        original == post_space
                        and original.isspace()
                    ):

                        next_char = (
                            latex[space_end]
                            if space_end < len(latex)
                            else ""
                        )

                        # 控制词后面是字母：
                        # 保留一个空格，避免命令合并
                        if (
                            is_control_word(node)
                            and next_char
                            and next_char.isascii()
                            and next_char.isalpha()
                        ):
                            replacement = " "
                        else:
                            replacement = ""

                        edits.append((
                            space_start,
                            space_end,
                            replacement,
                        ))

            # ================================================
            # 3. 递归处理子节点
            # ================================================

            children = []

            nodelist = getattr(
                node,
                "nodelist",
                None,
            )

            if nodelist:
                children.extend(nodelist)

            nodeargs = getattr(
                node,
                "nodeargs",
                None,
            )

            if nodeargs:
                children.extend(nodeargs)

            nodeoptarg = getattr(
                node,
                "nodeoptarg",
                None,
            )

            if nodeoptarg is not None:
                children.append(nodeoptarg)

            if children:
                process_nodes(children)

    process_nodes(nodes)

    # 从后往前应用修改，避免源码位置偏移
    return apply_edits(latex, edits)

# ============================================================
# 9. 最终清洗函数
# ============================================================

def clean_latex(latex):

    if not isinstance(latex, str) or not latex.strip():
        return ""

    try:

        # 1. 删除外层环境
        latex = strip_outer_env(latex)

        # 2. 补全缺失参数
        latex = add_missing_braces(latex)

        # 3. 归一化命令
        latex = normalize_commands(latex)

        # 4. 删除数学间距命令
        latex = remove_spacing_commands(latex)

        # 5. 删除所有普通空白
        latex = remove_whitespace(latex)

        # 6. 再次检查外层环境
        latex = strip_outer_env(latex)

        return latex.strip()

    except Exception:
        # 保留原始内容，避免异常数据被错误清空
        return latex.strip()


# ============================================================
# 10. 多进程 tqdm 初始化
# ============================================================

def init_worker(tqdm_lock):
    """
    为所有工作进程设置共享 tqdm 锁，
    避免多个进程同时刷新进度条造成输出错乱。
    """

    tqdm.set_lock(tqdm_lock)


# ============================================================
# 11. 单个 Parquet 文件处理
# ============================================================

def process_one_parquet(
    src_path,
    dst_path,
    file_index,
    file_count,
):

    src_path = Path(src_path)
    dst_path = Path(dst_path)

    # 读取 Parquet
    table = pq.read_table(src_path)

    if FORMULA_COL not in table.column_names:
        raise KeyError(
            f"{src_path} 不存在字段 {FORMULA_COL}"
        )

    formulas = table[FORMULA_COL].to_pylist()

    formula_count = len(formulas)

    # 显示当前文件完整路径
    tqdm.write(
        f"\n[开始处理] 文件 {file_index}/{file_count}\n"
        f"[文件位置] {src_path.resolve()}\n"
        f"[公式数量] {formula_count:,}"
    )

    cleaned = []

    # 每个文件使用独立的位置
    # 第 0 行留给总文件进度条
    progress_position = file_index

    with tqdm(
        total=formula_count,
        desc=f"文件 {file_index}/{file_count}",
        position=progress_position,
        leave=False,
        dynamic_ncols=True,
        unit="条",
        mininterval=0.5,
    ) as pbar:

        for formula_index, formula in enumerate(
            formulas,
            start=1,
        ):

            # 清洗当前公式
            result = clean_latex(formula)
            cleaned.append(result)

            # 显示当前文件中的公式序号
            pbar.set_postfix({
                "公式": f"{formula_index:,}/{formula_count:,}",
            })

            pbar.update(1)

    # ========================================================
    # 重建 Arrow Table
    # ========================================================

    idx = table.schema.get_field_index(FORMULA_COL)

    arrays = []

    for i, column in enumerate(table.columns):

        if i == idx:
            arrays.append(
                pa.array(
                    cleaned,
                    type=pa.string(),
                )
            )
        else:
            arrays.append(column)

    new_table = pa.Table.from_arrays(
        arrays,
        schema=table.schema,
    )

    # ========================================================
    # 写入文件
    # ========================================================

    dst_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pq.write_table(
        new_table,
        dst_path,
        compression=COMPRESSION,
        row_group_size=ROW_GROUP_SIZE,
        write_page_index=True,
    )

    tqdm.write(
        f"\n[完成] 文件 {file_index}/{file_count}\n"
        f"[输入] {src_path.resolve()}\n"
        f"[输出] {dst_path.resolve()}\n"
        f"[公式] {formula_count:,}"
    )

    return formula_count


# ============================================================
# 12. 主程序
# ============================================================

def main():

    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    files = sorted(
        input_dir.rglob("*.parquet")
    )

    if not files:
        raise FileNotFoundError(
            f"{input_dir} 下没有 Parquet 文件"
        )

    print("=" * 60)
    print(f"输入目录：{input_dir.resolve()}")
    print(f"输出目录：{output_dir.resolve()}")
    print(f"文件数量：{len(files)}")
    print(f"工作进程：{WORKERS}")
    print("=" * 60)

    total = 0
    failed = []

    # Windows 使用 spawn 多进程上下文
    ctx = mp.get_context("spawn")

    # 创建 tqdm 共享锁
    tqdm_lock = ctx.RLock()

    with ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=ctx,
        initializer=init_worker,
        initargs=(tqdm_lock,),
    ) as executor:

        futures = {}

        # 提交任务
        for file_index, src in enumerate(
            files,
            start=1,
        ):

            dst = output_dir / src.relative_to(input_dir)

            future = executor.submit(
                process_one_parquet,
                src,
                dst,
                file_index,
                len(files),
            )

            futures[future] = src

        # 总文件进度条
        with tqdm(
            total=len(futures),
            desc="总文件进度",
            position=0,
            leave=True,
            dynamic_ncols=True,
            unit="file",
        ) as pbar:

            for future in as_completed(futures):

                src = futures[future]

                try:
                    rows = future.result()
                    total += rows

                except Exception as e:

                    failed.append((src, str(e)))

                    tqdm.write(
                        f"\n[失败] {src}\n{e}"
                    )

                pbar.update(1)

                pbar.set_postfix({
                    "公式": f"{total:,}",
                    "失败": len(failed),
                })

    # ========================================================
    # 处理结果
    # ========================================================

    print("\n" + "=" * 60)
    print("处理完成")
    print("=" * 60)

    print(f"总文件数：{len(files)}")
    print(f"成功文件：{len(files) - len(failed)}")
    print(f"失败文件：{len(failed)}")
    print(f"处理公式：{total:,}")

    if failed:

        print("\n失败文件列表：")

        for path, error in failed:
            print(f"\n文件：{path}")
            print(f"错误：{error}")


# ============================================================
# 13. 测试
# ============================================================

if __name__ == "__main__":

    samples = [
        r"\begin{align*} x + y = 1 \end{align*}",

        r"\begin{align} a &= b \\ c &= d \end{align}",

        r"\dfrac{a+b}{c} \quad \text{hello world}",

        r"\frac 1 2",

        r"\frac12",

        r"\frac{1}{2}",

        r"\sqrt 2 + \sqrt{3}",

        r"\sqrt[3] x",

        r"\bar x + \hat y",

        r"a\  b\quad c\;d",

        r"\begin{equation} \mathrm{d}x \end{equation}",

        r"x\\y",

        r"\text{hello world}+\mathrm{d}x",

        r"\frac \alpha \beta",

        r"\frac a{b+c}",

        r"\text{当 }x=1\text{ 时，}y=2",

        r"\left( x + y \right) \qquad z",

        r"\pi n",
        r"\pi   n",
        r"\alpha x",
        r"\sin x",
        r"\cos y",
        r"\text{hello world}",
        r"\mathrm{d x}",
        r"\text{当 }x=1\text{ 时，}y=2",
        r"\frac{a+b}{c} + \pi n",
        r"\left( x + y \right)",
        r"a \\ b",
    ]

    print("========== 测试 ==========\n")

    for formula in samples:

        print("IN :", formula)
        print("OUT:", clean_latex(formula))
        print()

    if Path(INPUT_DIR).exists():
        main()
    else:
        print(f"[跳过] 输入目录不存在：{INPUT_DIR}")

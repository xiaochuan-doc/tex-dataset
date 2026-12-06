"""
清洗 OleehyO/latex-formulas 的 latex_formula 字段
1. 删除外层 align / align* 等环境
2. 删除多余空白（空格、\ 、\quad 等），但保留 \\ 和 \text/\mathrm 等
3. 归一化常见等价命令
4. 给 \frac 1 2 这类缺 {} 的写法补上括号
"""

import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow as pa
import pyarrow.parquet as pq


# ========================= 在这里改参数 =========================
INPUT_DIR = "./cleaned_formulas"          # 原始 parquet 目录
OUTPUT_DIR = "./cleaned_formulas_clean"   # 清洗后输出目录
WORKERS = 4                               # 并行进程数
FORMULA_COL = "latex_formula"             # 公式列名
# ==============================================================


OUTER_ENV_PATTERN = re.compile(
    r"""
    ^\s*
    \\begin\{(?P<env>
        align\*?|
        equation\*?|
        gather\*?|
        multiline\*?|
        flalign\*?|
        alignat\*?(?:\s*\{[^}]*\})?|
        displaymath|
        math
    )\}
    \s*
    (?P<body>.*)
    \s*
    \\end\{(?P=env)\}
    \s*$
    """,
    re.VERBOSE | re.DOTALL,
)

def strip_outer_env(latex: str) -> str:
    prev = None
    while prev != latex:
        prev = latex
        m = OUTER_ENV_PATTERN.match(latex)
        if m:
            latex = m.group("body").strip()
        else:
            break
    return latex


SPACING_CMDS = [
    r"\\quad", r"\\qquad", r"\\,", r"\\;", r"\\:", r"\\!", r"~",
    r"\\hspace\*?\{[^}]*\}", r"\\vspace\*?\{[^}]*\}",
    r"\\hskip\s*[^\\]*", r"\\vskip\s*[^\\]*",
    r"\\kern\s*[^\\]*", r"\\mkern\s*[^\\]*", r"\\mskip\s*[^\\]*",
]
SPACING_PATTERN = re.compile("|".join(SPACING_CMDS))
BACKSLASH_SPACE = re.compile(r"(?<!\\)\\ ")
WHITESPACE_PATTERN = re.compile(r"\s+")

def remove_whitespace(latex: str) -> str:
    ph = "<<<DSBS>>>"
    latex = latex.replace("\\\\", ph)
    latex = SPACING_PATTERN.sub("", latex)
    latex = BACKSLASH_SPACE.sub("", latex)
    latex = latex.replace("\\ ", "")
    latex = WHITESPACE_PATTERN.sub("", latex)
    latex = latex.replace(ph, "\\\\")
    return latex


NORMALIZE_MAP = [
    (r"\\dfrac\b", r"\\frac"),
    (r"\\tfrac\b", r"\\frac"),
    (r"\\cfrac\b", r"\\frac"),
    (r"\\sqrt\s*\[([^\]]*)\]", r"\\sqrt[\1]"),
    (r"\\leqslant\b", r"\\leq"),
    (r"\\geqslant\b", r"\\geq"),
    (r"\\leqq\b", r"\\leq"),
    (r"\\geqq\b", r"\\geq"),
    (r"\\le\b", r"\\leq"),
    (r"\\ge\b", r"\\geq"),
    (r"\\neq\b", r"\\ne"),
    (r"\\linebreak\b", r""),
    (r"\\nolinebreak\b", r""),
    (r"\\nonumber\b", r""),
    (r"\\notag\b", r""),
    (r"\\label\s*\{[^}]*\}", r""),
    (r"\\tag\s*\{[^}]*\}", r""),
    (r"\{\}", r""),
]
NORMALIZE_PATTERNS = [(re.compile(p), r) for p, r in NORMALIZE_MAP]

def normalize_commands(latex: str) -> str:
    for pat, repl in NORMALIZE_PATTERNS:
        latex = pat.sub(repl, latex)
    return latex


# 单参数 / 双参数命令补 {}
SINGLE_ARG_CMDS = [
    "sqrt", "bar", "hat", "tilde", "vec", "dot", "ddot",
    "underline", "overline", "widehat", "widetilde",
    "mathbf", "mathrm", "mathit", "mathsf", "mathtt",
    "boldsymbol", "mathbb", "mathcal", "mathfrak",
    "text", "textbf", "textit", "textrm",
]
DOUBLE_ARG_CMDS = [
    "frac", "dfrac", "tfrac", "cfrac",
    "binom", "tbinom", "dbinom",
    "overset", "underset",
]
ATOM = r"(?:\{[^{}]*\}|\\[a-zA-Z]+\*?|[a-zA-Z0-9]+|.)"

def _wrap_single(cmd: str, latex: str) -> str:
    pat = re.compile(rf"\\{cmd}(?!\s*\{{)\s*({ATOM})")
    return pat.sub(rf"\\{cmd}{{\1}}", latex)

def _wrap_double(cmd: str, latex: str) -> str:
    pat = re.compile(rf"\\{cmd}(?!\s*\{{)\s*({ATOM})\s*({ATOM})")
    return pat.sub(rf"\\{cmd}{{\1}}{{\2}}", latex)

def add_missing_braces(latex: str) -> str:
    for cmd in DOUBLE_ARG_CMDS:
        latex = _wrap_double(cmd, latex)
    for cmd in SINGLE_ARG_CMDS:
        latex = _wrap_single(cmd, latex)
    return latex


def clean_latex(latex: str) -> str:
    if not isinstance(latex, str) or not latex.strip():
        return ""
    latex = strip_outer_env(latex)
    latex = normalize_commands(latex)
    latex = add_missing_braces(latex)   # 先补 {}，此时还有空格
    latex = remove_whitespace(latex)
    latex = strip_outer_env(latex)
    latex = remove_whitespace(latex)
    return latex


def process_one_parquet(src_path: Path, dst_path: Path, formula_col: str = FORMULA_COL):
    table = pq.read_table(src_path)
    if formula_col not in table.column_names:
        raise KeyError(f"{src_path} 中没有列 {formula_col}，现有列: {table.column_names}")

    formulas = table.column(formula_col).to_pylist()
    cleaned = [clean_latex(f) for f in formulas]

    idx = table.schema.get_field_index(formula_col)
    new_arrays = []
    for i in range(len(table.column_names)):
        if i == idx:
            new_arrays.append(pa.array(cleaned, type=pa.string()))
        else:
            new_arrays.append(table.column(i))

    new_table = pa.Table.from_arrays(new_arrays, names=table.column_names)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(new_table, dst_path, compression="zstd")
    return len(cleaned)


def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        files = sorted(input_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{input_dir} 下没有找到 parquet 文件")

    print(f"输入: {input_dir}")
    print(f"输出: {output_dir}")
    print(f"找到 {len(files)} 个 parquet，开始清洗…")

    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futures = {}
        for src in files:
            rel = src.relative_to(input_dir)
            dst = output_dir / rel
            futures[ex.submit(process_one_parquet, src, dst, FORMULA_COL)] = src

        for fut in as_completed(futures):
            src = futures[fut]
            try:
                n = fut.result()
                print(f"  ✓ {src.name}  →  {n} 条")
            except Exception as e:
                print(f"  ✗ {src.name} 失败: {e}")

    print("全部完成。")


if __name__ == "__main__":
    samples = [
        r"\begin{align*} x + y = 1 \end{align*}",
        r"\begin{align} a &= b \\ c &= d \end{align}",
        r"\dfrac{a+b}{c} \quad \text{hello}",
        r"\frac 1 2",
        r"\frac12",
        r"\frac{1}{2}",
        r"\sqrt 2 + \sqrt{3}",
        r"\bar x + \hat y",
        r"a\  b\,c\;d",
        r"\begin{equation} \mathrm{d}x \end{equation}",
        r"x\\ y",
    ]
    print("===== 自测 =====")
    for s in samples:
        print(f"  IN : {s}")
        print(f"  OUT: {clean_latex(s)}")
        print()

    if Path(INPUT_DIR).exists():
        main()
    else:
        print(f"[跳过] 输入目录不存在: {INPUT_DIR}")
        print("请修改文件顶部的 INPUT_DIR / OUTPUT_DIR 后再运行。")
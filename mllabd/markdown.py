import re

from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml

_INLINE_RE = re.compile(r'\$\$(?P<large>(?:\\.|[^\\$`])+)\$\$|\$(?!\s)(?P<small>(?:\\.|[^\\$`])+)(?<!\s)\$(?!\d)', re.S)


def _inline(state, silent):
    pos = state.pos
    match = _INLINE_RE.match(state.src, pos)
    if match is None or (pos and state.src[pos - 1].isdigit()):
        return False
    large = match['large'] is not None
    if not match[match.lastgroup].strip():
        return False
    if not silent:
        token = state.push('formula', 'code', 0)
        token.content = match[match.lastgroup].strip()
        token.meta = {'large': large}
    state.pos = match.end()
    return True


def _block(state, start, end, silent):
    if state.is_code_block(start):
        return False
    first = state.getLines(start, start + 1, state.blkIndent, False).strip()
    if not first.startswith('$$'):
        return False
    lines, last = [first[2:]], start
    while not lines[-1].rstrip().endswith('$$'):
        last += 1
        if last >= end or state.isEmpty(last) or state.sCount[last] < state.blkIndent:
            return False
        lines.append(state.getLines(last, last + 1, state.blkIndent, False))
    text = '\n'.join(lines).rstrip()[:-2].strip()
    if not text or '$$' in text:
        return False
    if not silent:
        state.line = last + 1
        token = state.push('formula_block', 'div', 0)
        token.content = text
        token.map = [start, state.line]
    return True


def _show_inline(self, tokens, i, options, env):
    name = 'math display' if tokens[i].meta['large'] else 'math'
    return f'<code class="{name}">{escapeHtml(tokens[i].content)}</code>'


def _show_block(self, tokens, i, options, env):
    return f'<div class="math"><code class="math">{escapeHtml(tokens[i].content)}</code></div>\n'


_markdown = MarkdownIt('commonmark', {'html': False}).enable('table')
_markdown.inline.ruler.before('escape', 'formula', _inline)
_markdown.block.ruler.before('fence', 'formula_block', _block, {'alt': ['paragraph', 'reference', 'blockquote', 'list']})
_markdown.add_render_rule('formula', _show_inline)
_markdown.add_render_rule('formula_block', _show_block)

render = _markdown.render

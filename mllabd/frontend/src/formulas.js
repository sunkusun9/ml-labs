import katex from 'katex'
import 'katex/dist/katex.min.css'

export function withFormulas(html) {
  const page = new DOMParser().parseFromString(html, 'text/html')
  for (const code of page.querySelectorAll('code.math')) {
    const block = code.parentElement.matches('div.math')
    try {
      const drawn = page.createElement('span')
      drawn.innerHTML = katex.renderToString(code.textContent, {
        displayMode: block || code.matches('.display'), maxSize: 50,
      })
      code.replaceWith(drawn)
    } catch (e) {
      code.title = e.message
    }
  }
  return page.body.innerHTML
}

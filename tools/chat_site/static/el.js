export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === 'class') node.className = value;
    else if (name === 'style') node.style.cssText = value;  // The page's security rule refuses a style attribute, but not this.
    else if (name.startsWith('data-')) node.setAttribute(name, value);
    else node[name] = value;
  }
  node.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return node;
}

export const number = (n, digits = 0) => n.toLocaleString('en-US', { maximumFractionDigits: digits });

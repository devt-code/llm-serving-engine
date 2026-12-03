/** A small "?" that explains a term on hover or focus (tap on a phone). */
export function Help({ text }: { text: string }) {
  return (
    <button type="button" className="help" aria-label={text} data-tip={text}>
      ?
    </button>
  );
}

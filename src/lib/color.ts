/** From numbers between 0 and 1 to "#rrggbb", and back. */
export const toHex = (color: number[]) => `#${color.map((value) => Math.round(Math.min(1, Math.max(0, value)) * 255).toString(16).padStart(2, '0')).join('')}`;
export const fromHex = (hex: string) => [1, 3, 5].map((at) => Number((parseInt(hex.slice(at, at + 2), 16) / 255).toFixed(3)));

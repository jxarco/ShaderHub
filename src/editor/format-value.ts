import type { ValueType } from '@/engine/inspect';

export function formatValue(value: number, kind: ValueType['kind'], decimals = 3): string {
    if (kind === 'bool') return value ? 'true' : 'false';
    if (kind !== 'float' || !Number.isFinite(value)) return String(value);
    const size = Math.abs(value);
    return size >= 1e5 || (size > 0 && size < 1e-3) ? value.toExponential(2) : value.toFixed(decimals);
}

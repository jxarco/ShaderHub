import { useCallback, useEffect, useState } from 'react';

/** Something loaded from the network. The data is null while it loads, and a failed attempt can be repeated. `load` must be stable. */
export function useRequest<T>(load: () => Promise<T>) {
    const [result, setResult] = useState<{ load: () => Promise<T>; data: T | null; failed: boolean } | null>(null);
    const [attempt, setAttempt] = useState(0);

    useEffect(() => {
        let stale = false;
        load().then(
            (data) => !stale && setResult({ load, data, failed: false }),
            () => !stale && setResult({ load, data: null, failed: true })
        );
        return () => {
            stale = true;
        };
    }, [load, attempt]);

    /** Asks again, and keeps what there is until the answer comes. */
    const refresh = useCallback(() => setAttempt((current) => current + 1), []);
    const retry = useCallback(() => {
        setResult(null);
        refresh();
    }, [refresh]);
    // The answer to an earlier question is not an answer to this one
    const current = result?.load === load ? result : null;
    return { data: current?.data ?? null, failed: current?.failed ?? false, retry, refresh };
}

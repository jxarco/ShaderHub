import { useCallback, useEffect, useState } from 'react';
import { listCommunityShaders, type CommunityShader } from '@/data/community';

/** The public shaders. Null while they load. */
export function useCommunity() {
    const [shaders, setShaders] = useState<CommunityShader[] | null>(null);
    const [failed, setFailed] = useState(false);
    const [attempt, setAttempt] = useState(0);

    useEffect(() => {
        let stale = false;
        listCommunityShaders().then(
            (loaded) => {
                if (!stale) setShaders(loaded);
            },
            () => {
                if (!stale) setFailed(true);
            }
        );
        return () => {
            stale = true;
        };
    }, [attempt]);

    const retry = useCallback(() => {
        setFailed(false);
        setAttempt((current) => current + 1);
    }, []);
    return { shaders, failed, retry };
}

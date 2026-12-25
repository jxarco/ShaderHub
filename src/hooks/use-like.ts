import { useEffect, useRef, useState } from 'react';
import type { CommunityShader } from '@/data/community';
import { isLiked, setLiked } from '@/data/interactions';
import { useSession } from '@/hooks/use-session';

interface Like {
    /** Null while it is not known. */
    liked: boolean | null;
    likes: number;
}

/** Whether you like a shader, and how many do. It changes at once, and goes back if it could not be saved. */
export function useLike(shader: CommunityShader, onFail: (error: unknown) => void) {
    const { status, user } = useSession();
    const userId = user?.id;
    const [like, setLike] = useState<Like>({ liked: null, likes: shader.likes });
    /** What it should be in the end, and whether something is being saved. Changing it again meanwhile does not ask twice at once. */
    const wanted = useRef<boolean | null>(null);
    const saving = useRef(false);

    useEffect(() => {
        wanted.current = null;
        if (!userId) {
            setLike((current) => ({ ...current, liked: status === 'out' ? false : null }));
            return;
        }
        let stale = false;
        isLiked(userId, shader.id).then(
            (liked) => !stale && wanted.current === null && setLike((current) => ({ ...current, liked })),
            // It can still be tried
            () => !stale && setLike((current) => ({ ...current, liked: current.liked ?? false }))
        );
        return () => {
            stale = true;
        };
    }, [status, userId, shader.id]);

    const toggle = async () => {
        if (like.liked === null) return;
        wanted.current = !like.liked;
        setLike({ liked: wanted.current, likes: Math.max(0, like.likes + (wanted.current ? 1 : -1)) });
        if (saving.current) return;
        saving.current = true;
        let saved = like;
        try {
            while (wanted.current !== null && wanted.current !== saved.liked) {
                const liked: boolean = wanted.current;
                saved = { liked, likes: await setLiked(shader.id, liked) };
                if (liked === wanted.current) setLike(saved);
            }
        } catch (error) {
            wanted.current = saved.liked;
            setLike(saved);
            onFail(error);
        }
        saving.current = false;
    };
    return { ...like, toggle };
}

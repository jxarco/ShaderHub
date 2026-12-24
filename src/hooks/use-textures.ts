import { useEffect, useState } from 'react';
import { listAssets } from '@/data/community';
import type { V1Asset } from '@/format/v1';

/** The images a channel can read. Null while they load, and when they cannot. */
export function useTextures(): V1Asset[] | null {
    const [textures, setTextures] = useState<V1Asset[] | null>(null);
    useEffect(() => {
        let stale = false;
        listAssets().then(
            (assets) => !stale && setTextures(assets.filter(({ category }) => category === 'texture').sort((a, b) => a.name.localeCompare(b.name))),
            () => {}
        );
        return () => {
            stale = true;
        };
    }, []);
    return textures;
}

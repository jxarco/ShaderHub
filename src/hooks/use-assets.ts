import { useEffect, useState } from 'react';
import { listAssets } from '@/data/community';
import type { V1Asset } from '@/format/v1';

/** The images, sounds, videos and cubemaps that a channel can read. Null while they load, and when they cannot. */
export function useAssets(): V1Asset[] | null {
    const [assets, setAssets] = useState<V1Asset[] | null>(null);
    useEffect(() => {
        let stale = false;
        listAssets().then(
            (assets) => !stale && setAssets(assets.toSorted((a, b) => a.name.localeCompare(b.name))),
            () => {}
        );
        return () => {
            stale = true;
        };
    }, []);
    return assets;
}

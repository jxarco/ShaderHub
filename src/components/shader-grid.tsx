import { useState } from 'react';
import { CommunityCard } from '@/components/community-card';
import { Button } from '@/components/ui/button';
import type { CommunityShader } from '@/data/community';

const PAGE = 48;
export const GRID = 'grid grid-cols-[repeat(auto-fill,minmax(min(260px,100%),1fr))] gap-x-6 gap-y-8';

/** Cards of shaders, some at a time. */
export function ShaderGrid({ shaders }: { shaders: CommunityShader[] }) {
    const [limit, setLimit] = useState(PAGE);
    return (
        <>
            <ul className={GRID}>
                {shaders.slice(0, limit).map((shader) => (
                    <CommunityCard key={shader.id} shader={shader} />
                ))}
            </ul>
            {shaders.length > limit && (
                <div className="mt-10 text-center">
                    <Button variant="outline" size="lg" className="px-3.5" onClick={() => setLimit(limit + PAGE)}>
                        Show more
                    </Button>
                </div>
            )}
        </>
    );
}

export function LoadingGrid() {
    return (
        <div aria-busy="true" aria-label="Loading shaders" className={GRID}>
            {Array.from({ length: 8 }, (_, i) => (
                <div key={i} className="flex flex-col gap-2.5 motion-safe:animate-pulse">
                    <div className="aspect-video rounded-xl bg-secondary" />
                    <div className="h-4 w-1/2 rounded-sm bg-secondary" />
                    <div className="h-3.5 w-1/4 rounded-sm bg-secondary" />
                </div>
            ))}
        </div>
    );
}

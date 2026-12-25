import { useCallback } from 'react';
import { Link } from 'react-router';
import { LoadFailed, Message } from '@/components/message';
import { LoadingGrid, ShaderGrid } from '@/components/shader-grid';
import { Button } from '@/components/ui/button';
import { listLiked } from '@/data/interactions';
import { useRequest } from '@/hooks/use-request';

/** What whoever is signed in likes. */
export function LikedShaders({ userId }: { userId: string }) {
    const { data, failed, retry } = useRequest(useCallback(() => listLiked(userId), [userId]));
    if (failed) return <LoadFailed onRetry={retry} />;
    if (!data) return <LoadingGrid />;
    if (data.length) return <ShaderGrid shaders={data} />;
    return (
        <Message title="You have not liked any shader yet" text="Press the heart of one, at the top of the editor, to find it here.">
            <Button asChild size="lg" className="px-3.5">
                <Link to="/explore">Explore shaders</Link>
            </Button>
        </Message>
    );
}

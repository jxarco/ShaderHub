import { listCommunityShaders } from '@/data/community';
import { useRequest } from './use-request';

/** The public shaders. Null while they load. */
export function useCommunity() {
    const { data: shaders, failed, retry } = useRequest(listCommunityShaders);
    return { shaders, failed, retry };
}

import { useSyncExternalStore } from 'react';
import { getSession, subscribe } from '@/data/account';

/** Who is signed in. */
export const useSession = () => useSyncExternalStore(subscribe, getSession);

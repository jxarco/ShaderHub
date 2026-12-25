import { useEffect, useState } from 'react';
import type { EmailToken } from '@/data/account';

/** What the link of an email brought. It leaves the address, so it is not shared or kept in the history by mistake. */
export function useEmailToken(): EmailToken | null {
    const [token] = useState(() => {
        const params = new URLSearchParams(location.search);
        const [userId, secret] = [params.get('userId'), params.get('secret')];
        return userId && secret ? { userId, secret } : null;
    });
    useEffect(() => {
        if (token) history.replaceState(history.state, '', location.pathname);
    }, [token]);
    return token;
}

import { ENDPOINT, PROJECT } from '../../src/data/appwrite.ts';
import { act } from './actions.ts';
import { Refusal } from './context.ts';
import { createRequest, openDatabase, openFiles } from './database.ts';

/** Where Appwrite calls this. `npm run function` uploads it. */

interface Call {
    req: { headers: Record<string, string | undefined>; bodyText: string };
    res: { json: (body: object, status?: number) => unknown };
    error: (message: string) => void;
}

function parse(body: string): unknown {
    try {
        return JSON.parse(body);
    } catch {
        return null;
    }
}

export default async function main({ req, res, error }: Call) {
    const { headers } = req;
    const endpoint = process.env.APPWRITE_FUNCTION_API_ENDPOINT ?? ENDPOINT;
    const connect = (credentials: Record<string, string>) => createRequest(endpoint, { 'X-Appwrite-Project': PROJECT, ...credentials });
    try {
        // The key and the user are written by Appwrite in every call, whatever the caller says. The key only lasts for this one
        const request = connect({ 'X-Appwrite-Key': headers['x-appwrite-key'] ?? '' });
        const answer = await act(parse(req.bodyText), {
            db: openDatabase(request),
            files: openFiles(request),
            userId: headers['x-appwrite-user-id'] ?? '',
            account: async () => {
                const { name, emailVerification } = await connect({ 'X-Appwrite-JWT': headers['x-appwrite-user-jwt'] ?? '' })<{ name: string; emailVerification: boolean }>('GET', '/account');
                return { name, verified: emailVerification === true };
            },
            now: Date.now()
        });
        return res.json(answer);
    } catch (reason) {
        if (reason instanceof Refusal) return res.json({ problem: reason.message }, reason.status);
        error(reason instanceof Error ? (reason.stack ?? reason.message) : String(reason));
        return res.json({}, 500);
    }
}

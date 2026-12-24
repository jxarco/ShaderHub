import { expect, it } from 'vitest';
import { signInProblem } from './account';

it('explains why someone could not sign in', () => {
    expect(signInProblem({ code: 401, type: 'user_invalid_credentials' })).toMatch(/do not match/);
    expect(signInProblem({ code: 401, type: 'user_blocked' })).toMatch(/blocked/);
    expect(signInProblem({ code: 429 })).toMatch(/Too many/);
    expect(signInProblem({ code: 503 })).toMatch(/server/);
    expect(signInProblem(new TypeError('Failed to fetch'))).toMatch(/connection/);
});

import { Link } from 'react-router';
import { C, Key, List, Term } from './blocks';
import type { Section } from './contents';

const LINK = 'underline underline-offset-4 hover:no-underline';

export const COMMUNITY: Section = {
    id: 'community',
    title: 'Community',
    chapters: [
        {
            id: 'exploring',
            title: 'Exploring shaders',
            keywords: 'filter tags remix copy fork',
            Body: () => (
                <>
                    <p>
                        <Link to="/explore" className={LINK}>
                            Explore
                        </Link>{' '}
                        has the public shaders of everyone. Search by name, author or tag, and share the address to share the search. Leave the mouse on a card to see it run.
                    </p>
                    <p>Any of them opens in the editor. The first change you make turns it into a copy of your own, saved in this browser. The original never changes. You can save your copy in your account too, with a link to the original, unless its author does not allow it.</p>
                </>
            )
        },
        {
            id: 'older-shaders',
            title: 'Shaders from before 1.0',
            keywords: 'first version v1 legacy',
            Body: () => (
                <>
                    <p>They run here too, with a few differences:</p>
                    <List>
                        <li>
                            <Term>They start in 16:9,</Term> as they were then. Their author can choose another aspect. New shaders fill the space they have.
                        </li>
                        <li>
                            <Term>Pixels start at 0.5.</Term> <C>fragCoord</C> used to be half a pixel further.
                        </li>
                        <li>
                            <Term>The mouse uses real pixels.</Term> On screens with a high density, <C>iMouse</C> used to have a different size from <C>iResolution</C>.
                        </li>
                        <li>
                            <Term>The rows of the keyboard are in the order of the docs.</Term> Row 1 is the press and row 2 the switch. They used to be the other way round.
                        </li>
                        <li>
                            <Term>A compute pass has one storage.</Term> There used to be two, which took turns in each frame.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'saving',
            title: 'Saving in your account',
            keywords: 'save private public publish delete limits',
            Body: () => (
                <>
                    <p>
                        <Term>Save</Term>, at the top of the editor, puts a shader in your account, and so does <Key>Ctrl S</Key> or <Key>⌘ S</Key>. The first time it asks for a name, and who can see it. It is private unless you choose something else.
                    </p>
                    <List>
                        <li>
                            <Term>What you write stays in this browser</Term> until you save it again. You can leave and come back to your unsaved changes, or discard them.
                        </li>
                        <li>
                            <Term>Your profile has all of them,</Term> also the private ones, which only you see. The ones that are not saved yet come first. There you can change their details, make them public or private, and delete them.
                        </li>
                        <li>
                            <Term>To show a shader to everyone,</Term> your email has to be confirmed. If you make it private again, nobody else can read its comments either.
                        </li>
                        <li>
                            <Term>There is room for 200 shaders</Term> in an account, with up to 128 KB of code in each one, and for 10 new ones in an hour.
                        </li>
                        <li>
                            <Term>Your own images are not saved with them.</Term> The ones that come with a Unity graph stay in this browser. In other places, the shader reads an empty texture instead.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'likes',
            title: 'Likes and comments',
            keywords: 'heart reply mention',
            Body: () => (
                <>
                    <p>With an account, the heart at the top of the editor says that you like the shader of someone else. Everyone sees how many people like it, and Explore can sort by that.</p>
                    <p>
                        The comments are next to the details of each shader. To write one you need a username, and your email confirmed. It can have links, <C>**bold**</C>, <C>*italic*</C> and the <C>@name</C> of someone.
                    </p>
                    <List>
                        <li>
                            <Term>Replies stay under the comment they answer.</Term> If its author deletes that comment, its replies go too.
                        </li>
                        <li>
                            <Term>There is a limit in a short time,</Term> for likes and for comments, to stop programs that write on their own.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'collections',
            title: 'Collections',
            keywords: 'list playlist favorites liked',
            Body: () => (
                <>
                    <p>
                        A collection is a list of shaders, yours or from others: examples of noise, ideas for a project, or what a class needs. <Term>Add to a collection</Term> is in the details of each shader, and in the menu of yours.
                    </p>
                    <List>
                        <li>
                            <Term>They start private.</Term> Make one public to share its address, or to show it in your profile.
                        </li>
                        <li>
                            <Term>A private shader stays private</Term> inside of a public collection: only you see it there.
                        </li>
                        <li>
                            <Term>There is room for 30,</Term> with up to 100 shaders in each one. A shader can be in several.
                        </li>
                    </List>
                    <p>The shaders you like are in your profile too, in a list that only you see.</p>
                </>
            )
        },
        {
            id: 'accounts',
            title: 'Accounts and profiles',
            keywords: 'sign in sign up register password username avatar email profile bio',
            Body: () => (
                <>
                    <p>
                        Accounts from before 1.0 work here too. Each author has a page with their public shaders, at <C>/user/</C> and their name.
                    </p>
                    <p>
                        To create one, choose <Term>Sign in</Term> at the top of any page and then <Term>Create an account</Term>. Your username is in the address of your page, so everyone sees it. Your email is only for you: we send a link to confirm that it is yours, and another one if you forget your password.
                    </p>
                    <p>
                        <Term>Edit profile</Term>, in your own page, changes your name, what you tell about yourself, and your picture: the one of a public shader of yours, or the one you have on GitHub. You can also make your page private. Your public shaders stay in Explore, with your name.
                    </p>
                </>
            )
        },
        {
            id: 'sharing',
            title: 'Sharing',
            keywords: 'share embed iframe link blog website copy',
            Body: () => (
                <>
                    <p>
                        <Term>Share</Term>, below the result of a shader, has its link, and the code to put it in another page: a blog, a portfolio, or the slides of a class. It works for any public shader, yours or from others.
                    </p>
                    <p>Copy the code where the other page accepts HTML. If you change the shader later, it changes there too, once you save it.</p>
                    <List>
                        <li>
                            <Term>With controls,</Term> it has a bar to restart it, pause it and see it in full screen, and a link to the shader with its name and its author. Without them, there is only the shader.
                        </li>
                        <li>
                            <Term>Its size is the one of the iframe.</Term> Change <C>width</C> and <C>height</C> in the code. The bar takes 45 pixels of the height. A shader with an aspect only needs the <C>width</C>, and if the iframe has another shape, the page is seen around it.
                        </li>
                        <li>
                            <Term>Sound, the microphone and the webcam wait for a click.</Term> For the last two, the other page has to allow them, and the code already says so.
                        </li>
                        <li>
                            <Term>The wheel moves the page,</Term> so there is no zoom, and <C>iMouse.scroll</C> does not change. Out of sight, the shader stops.
                        </li>
                        <li>
                            <Term>The code cannot be changed there,</Term> and seeing it does not count as a view.
                        </li>
                    </List>
                    <p>If you make a shader private or delete it, it can no longer be seen in other pages either.</p>
                </>
            )
        }
    ]
};

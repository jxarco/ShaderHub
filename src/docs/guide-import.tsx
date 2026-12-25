import { Link } from 'react-router';
import { C, List, NotYet, Table, Term } from './blocks';
import type { Section } from './contents';

const LINK = 'underline underline-offset-4 hover:no-underline';

export const IMPORTING: Section = {
    id: 'importing',
    title: 'Importing',
    chapters: [
        {
            id: 'unity-shader-graph',
            title: 'Unity Shader Graph',
            keywords: 'shadergraph unitypackage subgraph convert HLSL',
            Body: () => (
                <>
                    <p>
                        In{' '}
                        <Link to="/new" className={LINK}>
                            New shader
                        </Link>
                        , choose Unity Shader Graph, or drop the files on the page. The graph becomes code that you can read and change, in WGSL or in GLSL. The files never leave your browser. There are also some examples there, by people who shared theirs.
                    </p>
                    <List>
                        <li>
                            A <C>.shadergraph</C> on its own is enough to start. Graphs from Unity 2018 to Unity 6 work, for any render pipeline.
                        </li>
                        <li>
                            Subgraphs, <C>.hlsl</C> functions and images live in other files. Add those too, or the whole folder. With their <C>.meta</C> files there is no doubt about which one is which.
                        </li>
                        <li>
                            A <C>.unitypackage</C> already has everything together.
                        </li>
                        <li>
                            A <C>.shadersubgraph</C> opens as well, and shows its first output.
                        </li>
                    </List>
                    <p>Before it opens, you see what is missing. An image that did not come is replaced with a grid, some noise or a plain color, depending on its name. You can choose another one later in Channels.</p>
                </>
            )
        },
        {
            id: 'unity-parts',
            title: 'What each part becomes',
            keywords: 'node property keyword custom function scene color depth',
            Body: () => (
                <>
                    <Table
                        head={['In Unity', 'Here']}
                        rows={[
                            ['A node', 'A variable with its name. Inspect it to see it on the model'],
                            ['A property', 'A uniform with its control. A color brighter than the screen also has an intensity'],
                            ['A texture', 'A channel, with a name of its own in the code'],
                            ['A keyword', 'A uniform that chooses the branch'],
                            ['A subgraph', 'A function'],
                            ['A custom function', 'The same function, translated from HLSL'],
                            ['The vertex and fragment blocks', <><C>mainVertex</C> and <C>mainFragment</C></>],
                            ['Transparency and alpha clip', 'An Image pass that mixes the model with what is behind'],
                            ['Scene Color and Scene Depth', 'A Buffer called Scene, with a floor and some spheres to look at'],
                            ['A fullscreen graph', <>An Image pass over that same scene, which is also what <C>_MainTex</C> reads</>]
                        ]}
                    />
                    <p>The helpers that the graph needs, such as its noise, go in Common.</p>
                </>
            )
        },
        {
            id: 'unity-differences',
            title: 'What looks different',
            keywords: 'light shadows unityPosition scenePosition linear color',
            Body: () => (
                <List>
                    <li>
                        <Term>The light is always the same.</Term> There is one light and a sky, without shadows. Lit graphs of the high definition pipeline, such as fabric, hair or eyes, use the common kind of surface.
                    </li>
                    <li>
                        <Term>Cubemaps are a painted sky,</Term> and 3D textures are noise.
                    </li>
                    <li>
                        <Term>The space is the one of Unity.</Term> There, z goes the other way round and models are smaller. <C>unityPosition</C> and <C>scenePosition</C>, in Common, go from one to the other.
                    </li>
                    <li>
                        <Term>Colors are calculated as light,</Term> like in a Unity project with linear color. The last line turns them into the colors of the screen.
                    </li>
                    <li>
                        <Term>Nodes that only make sense inside of Unity,</Term> such as the ones of its water, let their value through.
                    </li>
                </List>
            )
        },
        {
            id: 'your-files',
            title: 'Models and images',
            keywords: 'gltf glb upload obj png jpg',
            soon: true,
            Body: () => (
                <NotYet>
                    <ul className="grid gap-1.5">
                        <li>
                            <Term>3D models.</Term> Use your own <C>.glb</C> or <C>.gltf</C> file in a Mesh pass.
                        </li>
                        <li>
                            <Term>Images.</Term> Read your own pictures in a channel. For now, an image needs <a href="#images-by-address" className={LINK}>an address</a>.
                        </li>
                    </ul>
                </NotYet>
            )
        }
    ]
};

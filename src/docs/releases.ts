/** What changed in each release, newest first. Releases close to each other are told together. */
export interface Release {
    version: string;
    /** By topic. `Names` between backticks come from the code. */
    changes: [topic: string, text: string][];
}

export const RELEASES: Release[] = [
    {
        version: '1.0',
        changes: [
            ['Mesh passes', 'Vertex and fragment code on a torus, a sphere, a cube or a plane, with an orbit camera and smooth edges. Other passes can read the result.'],
            ['Volume passes', 'A texture in 3D, with up to 128 voxels on each side, that other passes can read. It has memory, you can go through its slices, and there are templates for voxels and for clouds.'],
            ['Unity', 'Import a Shader Graph from Unity 2018 to Unity 6, in WGSL or in GLSL, with its subgraphs, functions, properties and images.'],
            ['Compute', 'Compute passes share their storage with the other passes, and it can be a struct, or as big as the canvas.'],
            ['Inputs', 'The keyboard, sounds, videos and cubemaps work in GLSL too. Also the microphone, the webcam, and any address.'],
            ['Uniforms and images in the code', 'Declare a uniform and its comment gives it a value, a range and a control, right on its line. Images work the same way, from any address, and so do cubemaps, from a panorama or from their six faces.'],
            ['Snippets', 'A new library, with a live picture of each one. Write the name of a function and it is added with everything it needs. You can also save your own.'],
            ['Inspecting', 'Click a variable, or select an expression, to see it on the canvas and read its value at any pixel.'],
            ['Search', 'One for everything: shaders, lessons, docs, snippets and people, from any page and with the keyboard. Write the name of a concept, and it goes to the part of the lesson that explains it.'],
            ['Lessons', 'The first four. “From triangle to pixel” is where to start: the whole graphics pipeline, with figures to play with and no code. “Vectors” and “Angles and waves” are the mathematics that you need, told in the same way with a car and its wheels. “From UVs to stripes” has your first lines of code, and a picture to match.'],
            ['Engine', 'A new one runs the editor, the lessons and the previews. WGSL and GLSL have the same features and draw the same pixels.'],
            ['Exporting', 'Save a PNG in up to 4K, a GIF, or a video in MP4 or WebM. Each frame is drawn at its exact moment, so it is smooth on any device, or you can record live, with sound.'],
            ['Settings', 'Choose the antialiasing and the resolution of shaders, for devices of any speed, and the side of the preview. The change shows right away.'],
            ['Editor', 'A new design. Shaders are saved in the browser as you write, without an account, and removing something can be undone. Mistakes in Common are marked in Common, on their line.'],
            ['Remixing', 'Any shader opens in the same editor. The first change makes a copy of your own, with a link to the original.'],
            ['Sharing', 'A new way to put a shader in another page, lighter, with or without controls. The ones that were already in other pages keep working, with the new design.'],
            ['Community', 'Every card runs its shader while the mouse is on it, and Explore has filters by language and by tag. Old links keep working.'],
            ['Preprocessor', 'Also `#undef`, `#ifdef`, `#ifndef` and `#elif`.'],
            ['Coordinates', '`fragCoord` starts at 0.5, not at 1, and `iMouse` uses the same pixels as `iResolution`.']
        ]
    },
    {
        version: '0.18 – 0.18.1',
        changes: [
            ['Inputs', 'Video channels, texture samplers in WebGL, `iMouse.scroll` and `iRefreshRate`.'],
            ['Editor', 'Look at the buffers one by one. More suggestions, noise, math and color snippets in WGSL, and a template to write text.'],
            ['Community', 'Profiles at the name of each user, and previews that follow the mouse.']
        ]
    },
    {
        version: '0.17 – 0.17.2',
        changes: [
            ['Community', 'Collections, a page for the shaders you like, likes from Explore, and better profiles.'],
            ['Editor', 'Values of uniforms and defines on hover, numbers next to the sliders, and better suggestions in GLSL.'],
            ['Inputs', '`iDate`, and a texture to draw text, by otaviogood.']
        ]
    },
    {
        version: '0.16 – 0.16.1',
        changes: [
            ['Community', 'Live previews in the home page, view counts, and trending shaders.'],
            ['Editor', 'A keyboard template, and better snippets and suggestions.']
        ]
    },
    {
        version: '0.13 – 0.15',
        changes: [
            ['Languages', 'Shaders in GLSL, on WebGL. Defines with several lines, and images the right way up in WebGPU.'],
            ['Editor', 'A snippet library, from fragcoord.xyz by Xor, a compile log, and compiling while you write.'],
            ['Inputs', 'Mipmaps in textures.'],
            ['Community', 'Private profiles, and better pages on phones.']
        ]
    },
    {
        version: '0.10 – 0.12',
        changes: [
            ['Community', 'Comments and replies, search with sorting and pages, avatars, and password recovery. Each author chooses who can see and remix a shader.'],
            ['Inputs', 'Sound channels, and touch on the canvas.'],
            ['Editor', 'Preprocessor directives.'],
            ['Design', 'A new logo and a new look.']
        ]
    },
    {
        version: '0.7 – 0.9',
        changes: [
            ['Compute', 'Compute passes, with their directives and storage buffers.'],
            ['Inputs', 'Cubemaps, and a choice of texture samplers.'],
            ['Community', 'Private shaders, and exporting the code of yours.'],
            ['Editor', 'Quick help, better suggestions, and faster loading.']
        ]
    },
    {
        version: '0.5 – 0.6',
        changes: [
            ['Passes', 'Several passes in a shader.'],
            ['Inputs', 'The keyboard, and more types of uniforms with their own limits.'],
            ['Community', 'Remixes, likes, filters in Explore, and shaders inside other pages.'],
            ['Export', 'Recording a shader.'],
            ['Docs', 'The first ones.']
        ]
    },
    {
        version: '0.1 – 0.4',
        changes: [
            ['Engine', 'WebGPU, with time, resolution, mouse, custom uniforms and the first texture channels.'],
            ['Editor', 'The first code editor.'],
            ['Community', 'Accounts, profiles and saved shaders.']
        ]
    }
];

# Asset credits

## Plush toys

[Teddy Bears and Plush](https://vinish.dev/free-3d-models/teddy-bears-and-plush) by [vinish.dev](https://vinish.dev/free-3d-models/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Patchwork Teddy Bear, Giant Teddy Bear, Panda Plush, Bunny Plush, Elephant Plush, Unicorn Plush, Dinosaur Plush, Octopus Plush, Whale Plush, Fox Plush, Penguin Plush and Sleepy Cat Plush.

The original GLBs in `assets/source` retain their embedded author credits. The converted versions use centered Z-up coordinates, per-material OBJ geometry, PNG base color textures, simplified materials, V-HACD collision hulls and individual size adjustments for the scene. Normal maps and clearcoat are omitted in the classic renderer. See [catalog.json](assets/plush/catalog.json) for credits per model.

## SO-101

[MuJoCo Menagerie robotstudio_so101](https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101), based on [The Robot Studio SO-101](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101), with model contributions from I2RT Robotics. Distributed under the [Apache License 2.0](assets/so101/LICENSE).

The source tree in `assets/so101` is unmodified. The generated `scene.xml` adapts asset paths, base orientation, solver and display settings, adds the work area, lights, props, cameras, toys and initial pose, and keeps the original wrist camera.

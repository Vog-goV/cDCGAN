import torch
import torchvision
import matplotlib.pyplot as plt
import config
import model_baseline as model
 
device = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = len(config.CLASSES)
 
# Load the trained Generator (no training here)
generator = model.Generator().to(device)
weights = torch.load(config.OUTPUT_DIR / config.GENERATE_TRY / "generator.pt", map_location=device)
generator.load_state_dict(weights)
generator.eval()
 
# Pictures are saved next to the generator: outputs/TryNN/generated
out_dir = config.OUTPUT_DIR / config.GENERATE_TRY / "generated"
out_dir.mkdir(exist_ok=True)
 
 
def show_images(images, title, path, nrow=8):
    images = (images.detach().cpu() + 1) / 2          # range -1..1 -> 0..1
    grid = torchvision.utils.make_grid(images.clamp(0, 1), nrow=nrow, padding=2)
    torchvision.utils.save_image(grid, path)           # save the grid as a picture
    plt.figure(figsize=(6, 6))
    plt.imshow(grid.permute(1, 2, 0))
    plt.title(title)
    plt.axis("off")
    plt.show()
 
 
# 1. Eight new faces of every colour: one row = one colour
noise = torch.randn(N_CLASSES * 8, config.NOISE_DIM, 1, 1, device=device)
colours = torch.arange(N_CLASSES).repeat_interleave(8).to(device)
with torch.no_grad():
    images = generator(noise, colours)
show_images(images, "One row = one colour: " + ", ".join(c.replace("_hair", "") for c in config.CLASSES),
            out_dir / "1_colours.png")
 
# 2. The same 8 faces in every colour: only the colour changes, the noise is the same
noise = torch.randn(8, config.NOISE_DIM, 1, 1, device=device).repeat(N_CLASSES, 1, 1, 1)
with torch.no_grad():
    images = generator(noise, colours)
show_images(images, "Same noise, different colour", out_dir / "2_same_noise.png")
 
# 3. Interpolation: move slowly from noise z1 to noise z2, one row = one colour
z1 = torch.randn(1, config.NOISE_DIM, 1, 1, device=device)
z2 = torch.randn(1, config.NOISE_DIM, 1, 1, device=device)
 
steps = 10
mixed_noise = []
for a in torch.linspace(0, 1, steps):
    z = (1 - a) * z1 + a * z2
    mixed_noise.append(z)
mixed_noise = torch.cat(mixed_noise)                               # (10, 100, 1, 1)
 
mixed_noise = mixed_noise.repeat(N_CLASSES, 1, 1, 1)               # the same 10 steps for every colour
colours = torch.arange(N_CLASSES).repeat_interleave(steps).to(device)
with torch.no_grad():
    images = generator(mixed_noise, colours)
show_images(images, "Moving from z1 (left) to z2 (right), one row = one colour", out_dir / "3_interp_noise.png", nrow=steps)
 
# 4. Colour interpolation: the same face, the hair colour changes slowly from one colour to another
pairs = [("blonde_hair", "black_hair"), ("pink_hair", "blue_hair"), ("red_hair", "green_hair"),
         ("white_hair", "purple_hair"), ("orange_hair", "brown_hair")]
eye = torch.eye(N_CLASSES, device=device)                         # row k = one-hot of colour k
 
noise_list = []
colour_list = []
for c1, c2 in pairs:
    z = torch.randn(1, config.NOISE_DIM, 1, 1, device=device)      # one face for the whole row
    y1 = eye[config.CLASSES.index(c1)]
    y2 = eye[config.CLASSES.index(c2)]
    for a in torch.linspace(0, 1, steps):
        noise_list.append(z)
        colour_list.append((1 - a) * y1 + a * y2)                  # mixed colour, e.g. 0.67 blonde + 0.33 black
noise = torch.cat(noise_list)                                      # (50, 100, 1, 1)
mixed_colours = torch.stack(colour_list)                           # (50, 11)
 
# generator(noise, colours) wants colour NUMBERS, but here the colour is a mix,
# so we do what forward does by hand: glue noise + colour and run the layers
x = torch.cat([noise, mixed_colours.view(-1, N_CLASSES, 1, 1)], dim=1)   # (50, 111, 1, 1)
with torch.no_grad():
    images = generator.net(x)
show_images(images, "Same face, hair colour changes from left to right", out_dir / "4_interp_colour.png", nrow=steps)
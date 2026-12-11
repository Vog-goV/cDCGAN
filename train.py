import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import config
import model_baseline as model          # to try another model: change only this line
 
torch.manual_seed(config.SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)
N_CLASSES = len(config.CLASSES)
 
# New folder for every run: outputs/Try01, Try02, ...
run = 1
while (config.OUTPUT_DIR / f"Try{run:02d}").exists():
    run += 1
run_dir = config.OUTPUT_DIR / f"Try{run:02d}"
run_dir.mkdir(parents=True)
print("Saving to:", run_dir)
 
 
# ---------- 1. Data ----------
data = np.load(config.DATA_FILE)
images = torch.tensor(data["x"]).permute(0, 3, 1, 2)   # (N, 64, 64, 3) -> (N, 3, 64, 64)
images = images.float() / 127.5 - 1                    # pixel values: 0..255 -> -1..1
colours = torch.tensor(data["y"])                      # colour number of every image: 0..10
 
dataloader = DataLoader(TensorDataset(images, colours), batch_size=config.BATCH_SIZE, shuffle=True)
print("Number of images:", len(images))
print("Number of batches per epoch:", len(dataloader))
 
 
def show_images(images, title, path):
    images = (images.detach().cpu() + 1) / 2          # range -1..1 -> 0..1
    grid = torchvision.utils.make_grid(images.clamp(0, 1), nrow=8, padding=2)
    torchvision.utils.save_image(grid, path)           # save the grid as a picture
    plt.figure(figsize=(6, 8))
    plt.imshow(grid.permute(1, 2, 0))                  # (channels, H, W) -> (H, W, channels)
    plt.title(title)
    plt.axis("off")
 
 
# ---------- 2. Models, loss, optimisers ----------
generator = model.Generator().to(device)
discriminator = model.Discriminator().to(device)
 
criterion = nn.BCELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=config.LR, betas=(config.BETA1, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=config.LR, betas=(config.BETA1, 0.999))
 
# Fixed noise: 8 images of every colour, the same after every epoch
fixed_noise = torch.randn(N_CLASSES * 8, config.NOISE_DIM, 1, 1, device=device)
fixed_colours = torch.arange(N_CLASSES).repeat_interleave(8).to(device)   # 0,0,...,0, 1,1,... 10
 
 
# ---------- 3. Training ----------
G_losses = []        # Generator loss at every step
D_losses = []        # Discriminator loss at every step
D_real_scores = []   # D(x): score on real images
D_fake_scores = []   # D(G(z)): score on fake images
 
start_time = time.time()
 
for epoch in range(config.EPOCHS):
    for i, (real_images, real_colours) in enumerate(dataloader):
 
        real_images = real_images.to(device)
        real_colours = real_colours.to(device)
        batch_size = real_images.size(0)
        real_labels = torch.ones(batch_size, 1, device=device)    # label 1 = real
        fake_labels = torch.zeros(batch_size, 1, device=device)   # label 0 = fake
 
        # ======== Part 1: train the Discriminator ========
        optimizer_D.zero_grad()
        output_real = discriminator(real_images, real_colours)
        loss_real = criterion(output_real, real_labels)
 
        noise = torch.randn(batch_size, config.NOISE_DIM, 1, 1, device=device)
        fake_colours = torch.randint(0, N_CLASSES, (batch_size,), device=device)   # random colours
        fake_images = generator(noise, fake_colours)
        output_fake = discriminator(fake_images.detach(), fake_colours)
        loss_fake = criterion(output_fake, fake_labels)
 
        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizer_D.step()
 
        # ======== Part 2: train the Generator ========
        optimizer_G.zero_grad()
        output = discriminator(fake_images, fake_colours)
        loss_G = criterion(output, real_labels)
        loss_G.backward()
        optimizer_G.step()
 
        # ======== Save values for plotting ========
        G_losses.append(loss_G.item())
        D_losses.append(loss_D.item())
        D_real_scores.append(output_real.mean().item())
        D_fake_scores.append(output_fake.mean().item())
 
        # Print progress every 100 steps
        if i % 100 == 0:
            print(f"Epoch [{epoch+1}/{config.EPOCHS}]  Step [{i}/{len(dataloader)}]  "
                  f"Loss_D: {loss_D.item():.4f}  Loss_G: {loss_G.item():.4f}  "
                  f"D(x): {output_real.mean().item():.2f}  D(G(z)): {output_fake.mean().item():.2f}")
 
    # ======== End of epoch: images from the fixed noise, one row = one colour ========
    with torch.no_grad():
        progress_images = generator(fixed_noise, fixed_colours)
    show_images(progress_images, f"After epoch {epoch+1}", run_dir / f"epoch_{epoch+1:02d}.png")
    plt.close()
 
minutes = (time.time() - start_time) / 60
print(f"Training finished in {minutes:.1f} minutes")
 
 
# ---------- 4. Save the trained Generator: generate.py uses it, no training needed ----------
torch.save(generator.state_dict(), run_dir / "generator.pt")
 
 
# ---------- 5. Plots ----------
plt.figure(figsize=(10, 4))
plt.plot(D_losses, label="Discriminator loss")
plt.plot(G_losses, label="Generator loss")
plt.xlabel("Training step")
plt.ylabel("Loss")
plt.title("Generator and Discriminator loss during training")
plt.legend()
plt.savefig(run_dir / "loss.png")
 
plt.figure(figsize=(10, 4))
plt.plot(D_real_scores, label="D(x): score on real images")
plt.plot(D_fake_scores, label="D(G(z)): score on fake images")
plt.xlabel("Training step")
plt.ylabel("Average score (0 = fake, 1 = real)")
plt.title("What the Discriminator thinks during training")
plt.legend()
plt.savefig(run_dir / "scores.png")
 
show_images(progress_images, "Generated images (final), one row = one colour", run_dir / "final.png")
plt.show()
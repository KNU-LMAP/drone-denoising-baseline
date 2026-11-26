import torch

from tqdm import tqdm

def train(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_x, batch_y in tqdm(train_loader, total=len(train_loader), desc='Train', leave=False, dynamic_ncols=True):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
        
    return total_loss / max(1, num_batches)

@torch.no_grad()
def valid(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    num_batches = 0

    for batch_x, batch_y in tqdm(val_loader, total=len(val_loader), desc='Valid', leave=False, dynamic_ncols=True):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        val_loss += loss.item()
        num_batches += 1

    return (val_loss / max(1, num_batches))

@torch.no_grad()
def test(model, test_loader, criterion, device):
    model.eval()
    test_loss = 0.0
    num_batches = 0

    for batch_x, batch_y in tqdm(test_loader, total=len(test_loader), desc='Test', leave=False, dynamic_ncols=True):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        test_loss += loss.item()
        num_batches += 1
    
    return (test_loss / max(1, num_batches))

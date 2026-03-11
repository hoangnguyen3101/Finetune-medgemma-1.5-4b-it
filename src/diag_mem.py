import torch

def diagnose():
    if not torch.cuda.is_available():
        print("CUDA is not available.")
        return

    print("Device count: {}".format(torch.cuda.device_count()))
    for i in range(torch.cuda.device_count()):
        print("\n--- Device {}: {} ---".format(i, torch.cuda.get_device_name(i)))
        free, total = torch.cuda.mem_get_info(i)
        print("Free memory: {:.2f} GiB".format(free / 1024**3))
        print("Total memory: {:.2f} GiB".format(total / 1024**3))
        print("Used memory (reported by OS): {:.2f} GiB".format((total - free) / 1024**3))
        
        print("\nTorch memory stats:")
        print("Allocated: {:.2f} GiB".format(torch.cuda.memory_allocated(i) / 1024**3))
        print("Reserved: {:.2f} GiB".format(torch.cuda.memory_reserved(i) / 1024**3))

if __name__ == "__main__":
    diagnose()

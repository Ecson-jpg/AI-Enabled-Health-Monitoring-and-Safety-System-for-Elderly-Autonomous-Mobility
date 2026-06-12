import asyncio
from bleak import BleakClient

async def inspect_device(mac_address):
    """Connect to device and list all services/characteristics"""
    async with BleakClient(mac_address) as client:
        print(f"\nInspecting: {mac_address}")
        
        for service in client.services:
            print(f"\nService: {service.uuid}")
            for char in service.characteristics:
                props = char.properties
                print(f"   └─ {char.uuid}")
                print(f"        Properties: {props}")
                
                # Look for "notify" in properties
                if "notify" in props:
                    print(f"        NOTIFY UUID: {char.uuid}")

if __name__ == "__main__":
    # Once we get our products we can fill theses out
    O2_RING_MAC = ""
    POLAR_H10_MAC = ""
    
    asyncio.run(inspect_device(O2_RING_MAC))
    asyncio.run(inspect_device(POLAR_H10_MAC))
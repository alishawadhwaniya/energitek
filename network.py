"""
Network Connectivity Test for Roboflow API
"""

import requests
import socket
import base64
from PIL import Image
import io

ROBOFLOW_API_KEY = "IkWxvblb45hY3NrtrvpS"
ROBOFLOW_MODEL = "network-map-symbols/2"

def test_dns():
    """Test DNS resolution"""
    print("1. Testing DNS resolution...")
    try:
        ip = socket.gethostbyname('detect.roboflow.com')
        print(f"   ✓ DNS resolved: detect.roboflow.com -> {ip}")
        return True
    except socket.gaierror as e:
        print(f"   ✗ DNS resolution failed: {e}")
        print("   Suggestion: Check /etc/resolv.conf or try Google DNS (8.8.8.8)")
        return False

def test_connection():
    """Test basic HTTPS connection"""
    print("\n2. Testing HTTPS connection...")
    try:
        response = requests.get('https://detect.roboflow.com', timeout=10)
        print(f"   ✓ Connection successful (Status: {response.status_code})")
        return True
    except requests.exceptions.SSLError as e:
        print(f"   ✗ SSL Error: {e}")
        print("   Suggestion: SSL certificate issue or firewall blocking HTTPS")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"   ✗ Connection Error: {e}")
        print("   Suggestion: Firewall blocking or network issue")
        return False
    except requests.exceptions.Timeout:
        print("   ✗ Connection timeout")
        print("   Suggestion: Slow network or firewall blocking")
        return False
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False

def test_api_key():
    """Test API key validity"""
    print("\n3. Testing Roboflow API key...")
    try:
        # Create tiny test image
        img = Image.new('RGB', (100, 100), color='white')
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        url = f"https://detect.roboflow.com/{ROBOFLOW_MODEL}?api_key={ROBOFLOW_API_KEY}"
        
        response = requests.post(
            url,
            data=img_base64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=15
        )
        
        if response.status_code == 200:
            print("   ✓ API key is valid")
            result = response.json()
            print(f"   ✓ Model: {ROBOFLOW_MODEL}")
            print(f"   ✓ Predictions: {len(result.get('predictions', []))}")
            return True
        elif response.status_code == 401:
            print("   ✗ API key invalid or expired")
            print("   Suggestion: Check your Roboflow API key")
            return False
        elif response.status_code == 404:
            print("   ✗ Model not found")
            print(f"   Suggestion: Verify model '{ROBOFLOW_MODEL}' exists in your workspace")
            return False
        else:
            print(f"   ✗ API returned status {response.status_code}")
            print(f"   Response: {response.text[:200]}")
            return False
            
    except requests.exceptions.ConnectionError as e:
        print(f"   ✗ Cannot connect to API: {e}")
        return False
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False

def test_proxy():
    """Check proxy configuration"""
    print("\n4. Checking proxy configuration...")
    import os
    
    http_proxy = os.environ.get('http_proxy') or os.environ.get('HTTP_PROXY')
    https_proxy = os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
    
    if http_proxy or https_proxy:
        print(f"   HTTP Proxy: {http_proxy or 'Not set'}")
        print(f"   HTTPS Proxy: {https_proxy or 'Not set'}")
        print("   Note: Proxy detected - this may affect API access")
    else:
        print("   ✓ No proxy configured")
    
    return True

def suggest_solutions(dns_ok, connection_ok, api_ok):
    """Suggest solutions based on test results"""
    print("\n" + "=" * 70)
    print("DIAGNOSIS & SOLUTIONS")
    print("=" * 70)
    
    if not dns_ok:
        print("\n❌ DNS RESOLUTION FAILED")
        print("\nSolutions:")
        print("  1. Add Google DNS to /etc/resolv.conf:")
        print("     sudo nano /etc/resolv.conf")
        print("     Add: nameserver 8.8.8.8")
        print()
        print("  2. Or use systemd-resolved:")
        print("     sudo systemctl restart systemd-resolved")
        print()
        print("  3. Try temporarily:")
        print("     sudo sh -c 'echo \"nameserver 8.8.8.8\" > /etc/resolv.conf'")
        
    elif not connection_ok:
        print("\n❌ CONNECTION FAILED")
        print("\nSolutions:")
        print("  1. Check firewall:")
        print("     sudo ufw status")
        print("     sudo ufw allow out 443/tcp")
        print()
        print("  2. Try different network (mobile hotspot)")
        print()
        print("  3. Check if you're behind corporate firewall")
        print("     Contact IT to allow: detect.roboflow.com")
        
    elif not api_ok:
        print("\n❌ API ACCESS FAILED")
        print("\nSolutions:")
        print("  1. Verify API key in Roboflow dashboard:")
        print("     https://app.roboflow.com/")
        print()
        print("  2. Check model exists:")
        print("     Model: network-map-symbols/2")
        print()
        print("  3. Check API usage limits in dashboard")
        
    else:
        print("\n✅ ALL TESTS PASSED!")
        print("\nYour connection to Roboflow is working.")
        print("The detection pipeline should work now.")
        print("\nTry running:")
        print("  python3 debug_detection.py before.pdf")

def main():
    print("=" * 70)
    print("ROBOFLOW API CONNECTIVITY TEST")
    print("=" * 70)
    
    dns_ok = test_dns()
    connection_ok = test_connection() if dns_ok else False
    api_ok = test_api_key() if connection_ok else False
    test_proxy()
    
    suggest_solutions(dns_ok, connection_ok, api_ok)
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
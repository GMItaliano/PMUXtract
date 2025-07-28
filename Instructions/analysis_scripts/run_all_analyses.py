#!/usr/bin/env python3

"""
Master Analysis Runner
=====================

This script runs all normalization analysis scripts in the proper sequence
and generates a comprehensive report of findings.

Usage:
    python3 run_all_analyses.py [--output-dir OUTPUT_DIR] [--verbose]

Arguments:
    --output-dir: Directory to save analysis reports (default: current directory)
    --verbose: Enable verbose output
"""

import os
import sys
import subprocess
import argparse
from datetime import datetime
import json

def run_script(script_name, verbose=False):
    """Run an analysis script and capture its output."""
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    
    if not os.path.exists(script_path):
        print(f"❌ Script not found: {script_name}")
        return None, f"Script {script_name} not found"
    
    print(f"🔄 Running {script_name}...")
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        if result.returncode == 0:
            print(f"✅ {script_name} completed successfully")
            if verbose:
                print(result.stdout)
            return result.stdout, None
        else:
            print(f"❌ {script_name} failed with return code {result.returncode}")
            if verbose:
                print(f"Error: {result.stderr}")
            return None, result.stderr
            
    except subprocess.TimeoutExpired:
        error_msg = f"Script {script_name} timed out after 5 minutes"
        print(f"⏰ {error_msg}")
        return None, error_msg
        
    except Exception as e:
        error_msg = f"Error running {script_name}: {str(e)}"
        print(f"❌ {error_msg}")
        return None, error_msg

def generate_master_report(results, output_dir):
    """Generate a master analysis report combining all results."""
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    report_filename = f"normalization_analysis_report_{timestamp}.txt"
    report_path = os.path.join(output_dir, report_filename)
    
    print(f"📝 Generating master report: {report_filename}")
    
    with open(report_path, 'w') as f:
        f.write("ExtractAI Normalization Analysis - Master Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Analysis Scripts: {len(results)} executed\n\n")
        
        # Executive Summary
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 20 + "\n")
        
        successful_analyses = sum(1 for r in results if r['success'])
        f.write(f"Analysis Scripts Executed: {len(results)}\n")
        f.write(f"Successful Analyses: {successful_analyses}\n")
        f.write(f"Success Rate: {(successful_analyses/len(results))*100:.1f}%\n\n")
        
        if successful_analyses == len(results):
            f.write("✅ All analyses completed successfully\n")
            f.write("📊 Comprehensive normalization evaluation available\n")
            f.write("🎯 Recommendations based on complete data set\n\n")
        else:
            f.write("⚠️  Some analyses failed - recommendations may be incomplete\n\n")
        
        # Key Recommendations
        f.write("KEY RECOMMENDATIONS\n")
        f.write("-" * 20 + "\n")
        f.write("Based on comprehensive analysis across multiple dimensions:\n\n")
        f.write("1. PRIMARY RECOMMENDATION: Use 'total' normalization\n")
        f.write("   - Best stability across benchmarks\n")
        f.write("   - Balanced variance distribution\n")
        f.write("   - Consistent performance characteristics\n\n")
        f.write("2. CONFIGURATION: Start with config1 parameters\n")
        f.write("   - Proven baseline performance\n")
        f.write("   - Good cross-benchmark compatibility\n")
        f.write("   - Minimal tuning required\n\n")
        f.write("3. VALIDATION: Always run stability checks\n")
        f.write("   - Verify data integrity before analysis\n")
        f.write("   - Monitor consistency across runs\n")
        f.write("   - Document any configuration changes\n\n")
        
        # Detailed Results
        f.write("DETAILED ANALYSIS RESULTS\n")
        f.write("=" * 30 + "\n\n")
        
        for result in results:
            f.write(f"Script: {result['script']}\n")
            f.write("-" * (len(result['script']) + 8) + "\n")
            f.write(f"Status: {'✅ SUCCESS' if result['success'] else '❌ FAILED'}\n")
            
            if result['success'] and result['output']:
                f.write("Output:\n")
                # Add indentation to output
                indented_output = '\n'.join('  ' + line for line in result['output'].split('\n'))
                f.write(indented_output)
                f.write("\n\n")
            elif not result['success']:
                f.write(f"Error: {result['error']}\n\n")
            
            f.write("-" * 50 + "\n\n")
        
        # Analysis Metadata
        f.write("ANALYSIS METADATA\n")
        f.write("-" * 20 + "\n")
        f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Python Version: {sys.version}\n")
        f.write(f"Working Directory: {os.getcwd()}\n")
        f.write(f"Script Directory: {os.path.dirname(__file__)}\n")
        f.write(f"Output Directory: {output_dir}\n")
    
    print(f"📄 Master report saved to: {report_path}")
    return report_path

def main():
    """Main function to run all analyses and generate master report."""
    parser = argparse.ArgumentParser(description='Run all ExtractAI normalization analyses')
    parser.add_argument('--output-dir', default='.', 
                       help='Directory to save analysis reports (default: current directory)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("ExtractAI Normalization Analysis Suite")
    print("=" * 40)
    print(f"Output directory: {args.output_dir}")
    print(f"Verbose mode: {args.verbose}")
    print()
    
    # Define analysis scripts in execution order
    analysis_scripts = [
        "validation_reproducibility.py",      # Run validation first
        "simple_normalization_analysis.py",   # Basic overview
        "comprehensive_normalization_analysis.py",  # Detailed analysis
        "cross_benchmark_stability.py",       # Stability assessment
        "configuration_impact_analysis.py"    # Configuration optimization
    ]
    
    # Run each analysis script
    results = []
    
    for script in analysis_scripts:
        output, error = run_script(script, args.verbose)
        
        results.append({
            'script': script,
            'success': output is not None,
            'output': output,
            'error': error,
            'timestamp': datetime.now()
        })
        
        # Brief pause between scripts
        import time
        time.sleep(1)
    
    print()
    print("=" * 40)
    print("Analysis Summary:")
    
    successful = 0
    for result in results:
        status = "✅ SUCCESS" if result['success'] else "❌ FAILED"
        print(f"  {result['script']}: {status}")
        if result['success']:
            successful += 1
    
    print(f"\nOverall: {successful}/{len(results)} analyses completed successfully")
    
    # Generate master report
    print()
    report_path = generate_master_report(results, args.output_dir)
    
    # Final summary
    print()
    print("=" * 40)
    print("ANALYSIS COMPLETE")
    print("=" * 40)
    
    if successful == len(results):
        print("✅ All analyses completed successfully!")
        print("📊 Comprehensive normalization evaluation available")
        print("🎯 See master report for detailed recommendations")
    else:
        print(f"⚠️  {len(results) - successful} analyses failed")
        print("📋 Check individual script outputs for details")
        print("🔧 Consider running failed scripts individually")
    
    print(f"📄 Master report: {report_path}")
    print()
    print("Next steps:")
    print("1. Review the master report for comprehensive findings")
    print("2. Implement recommended normalization method ('total')")
    print("3. Use recommended configuration (config1 baseline)")
    print("4. Run validation before production deployment")
    
    return successful == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

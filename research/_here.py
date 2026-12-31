"""Lets these scripts find the engine and the Studio."""
import os,sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0]=[ROOT+'/egypt',ROOT,ROOT+'/tests']

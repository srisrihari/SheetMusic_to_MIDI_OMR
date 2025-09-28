"""
Convert PrIMuS semantic tokens to MIDI files and audio.
Handles the complete pipeline: Semantic Tokens → MIDI → Audio
"""
import re
import torch
import numpy as np
import pretty_midi
import mido
from typing import List, Dict, Tuple, Optional
import logging
import soundfile as sf
from pathlib import Path

logger = logging.getLogger(__name__)

class SemanticToMIDIConverter:
    """Convert PrIMuS semantic tokens to MIDI files."""
    
    def __init__(self, tempo: int = 120):
        """
        Initialize converter.
        
        Args:
            tempo: Default tempo in BPM
        """
        self.tempo = tempo
        
        # Note duration mappings (in quarter note lengths)
        self.duration_map = {
            'whole': 4.0,
            'half': 2.0,
            'quarter': 1.0,
            'eighth': 0.5,
            'sixteenth': 0.25,
            'thirty_second': 0.125,
            'sixty_fourth': 0.0625
        }
        
        # Rest duration mappings
        self.rest_duration_map = self.duration_map.copy()
        
        # Time signature mappings
        self.time_signature_map = {
            '4/4': (4, 4),
            '3/4': (3, 4),
            '2/4': (2, 4),
            '6/8': (6, 8),
            '9/8': (9, 8),
            '12/8': (12, 8),
            '2/2': (2, 2),
            'C': (4, 4),  # Common time
            'C/': (2, 2)  # Cut time
        }
        
        # Key signature mappings (number of sharps/flats)
        self.key_signature_map = {
            'CM': 0, 'GM': 1, 'DM': 2, 'AM': 3, 'EM': 4, 'BM': 5, 'F#M': 6, 'C#M': 7,
            'FM': -1, 'BbM': -2, 'EbM': -3, 'AbM': -4, 'DbM': -5, 'GbM': -6, 'CbM': -7,
            'Am': 0, 'Em': 1, 'Bm': 2, 'F#m': 3, 'C#m': 4, 'G#m': 5, 'D#m': 6, 'A#m': 7,
            'Dm': -1, 'Gm': -2, 'Cm': -3, 'Fm': -4, 'Bbm': -5, 'Ebm': -6, 'Abm': -7
        }
        
        # Clef mappings (MIDI octave offset)
        self.clef_map = {
            'treble': 0,
            'G2': 0,
            'bass': -24,  # Bass clef is 2 octaves lower
            'F4': -24,
            'alto': -12,  # Alto clef is 1 octave lower
            'C3': -12,
            'C1': 0,  # Soprano clef
            'C2': -6,  # Mezzo-soprano clef
            'C4': -18, # Tenor clef
            'C5': -30  # Baritone clef
        }
    
    def _parse_note_token(self, token: str) -> Optional[Tuple[int, float]]:
        """
        Parse a note token to extract pitch and duration.
        
        Args:
            token: Note token like 'note-C4_quarter' or 'note-F#5_eighth'
            
        Returns:
            Tuple of (midi_pitch, duration) or None if invalid
        """
        # Pattern: note-{pitch}{octave}_{duration}
        match = re.match(r'note-([A-G][#b]?)(\d+)_(\w+)', token)
        if not match:
            return None
        
        pitch_name, octave_str, duration_name = match.groups()
        
        try:
            octave = int(octave_str)
            duration = self.duration_map.get(duration_name, 1.0)
            
            # Convert pitch name to MIDI number
            midi_pitch = self._pitch_to_midi(pitch_name, octave)
            
            return midi_pitch, duration
            
        except (ValueError, TypeError):
            return None
    
    def _parse_rest_token(self, token: str) -> Optional[float]:
        """
        Parse a rest token to extract duration.
        
        Args:
            token: Rest token like 'rest-quarter'
            
        Returns:
            Duration in quarter notes or None if invalid
        """
        # Pattern: rest-{duration}
        match = re.match(r'rest-(\w+)', token)
        if not match:
            return None
        
        duration_name = match.group(1)
        return self.rest_duration_map.get(duration_name, 1.0)
    
    def _pitch_to_midi(self, pitch_name: str, octave: int) -> int:
        """
        Convert pitch name and octave to MIDI number.
        
        Args:
            pitch_name: Pitch name like 'C', 'F#', 'Bb'
            octave: Octave number
            
        Returns:
            MIDI pitch number
        """
        # Base pitch values (C=0, D=2, E=4, F=5, G=7, A=9, B=11)
        base_pitches = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
        
        # Get base pitch
        base_pitch = base_pitches[pitch_name[0]]
        
        # Apply accidentals
        if len(pitch_name) > 1:
            if pitch_name[1] == '#':
                base_pitch += 1
            elif pitch_name[1] == 'b':
                base_pitch -= 1
        
        # Calculate MIDI number (C4 = 60)
        midi_number = base_pitch + (octave + 1) * 12
        
        # Clamp to valid MIDI range
        return max(0, min(127, midi_number))
    
    def _parse_time_signature(self, token: str) -> Optional[Tuple[int, int]]:
        """Parse time signature token."""
        # Pattern: timeSignature-{numerator}/{denominator}
        match = re.match(r'timeSignature-(.+)', token)
        if not match:
            return None
        
        time_sig_str = match.group(1)
        return self.time_signature_map.get(time_sig_str, (4, 4))
    
    def _parse_key_signature(self, token: str) -> Optional[int]:
        """Parse key signature token."""
        # Pattern: keySignature-{key}
        match = re.match(r'keySignature-(.+)', token)
        if not match:
            return None
        
        key_str = match.group(1)
        return self.key_signature_map.get(key_str, 0)
    
    def _parse_clef(self, token: str) -> Optional[str]:
        """Parse clef token."""
        # Pattern: clef-{clef_type}
        match = re.match(r'clef-(.+)', token)
        if not match:
            return None
        
        return match.group(1)
    
    def semantic_tokens_to_midi(
        self, 
        tokens: List[str], 
        output_path: Optional[str] = None
    ) -> pretty_midi.PrettyMIDI:
        """
        Convert semantic token sequence to MIDI file.
        
        Args:
            tokens: List of semantic tokens
            output_path: Optional path to save MIDI file
            
        Returns:
            PrettyMIDI object
        """
        # Create MIDI object
        midi = pretty_midi.PrettyMIDI(initial_tempo=self.tempo)
        
        # Create instrument (piano)
        instrument = pretty_midi.Instrument(program=0)
        
        # Parse tokens and build musical events
        current_time = 0.0
        clef_offset = 0  # MIDI offset based on clef
        time_signature = (4, 4)
        key_signature = 0
        
        # Track current measure timing
        beats_per_measure = 4
        beat_duration = 60.0 / self.tempo  # Duration of one beat in seconds
        
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            
            # Parse different token types
            if token.startswith('clef-'):
                clef_type = self._parse_clef(token)
                if clef_type:
                    clef_offset = self.clef_map.get(clef_type, 0)
                    logger.debug(f"Set clef: {clef_type} (offset: {clef_offset})")
            
            elif token.startswith('timeSignature-'):
                time_sig = self._parse_time_signature(token)
                if time_sig:
                    time_signature = time_sig
                    beats_per_measure = time_sig[0]
                    # Update beat duration based on denominator
                    beat_duration = (60.0 / self.tempo) * (4.0 / time_sig[1])
                    logger.debug(f"Set time signature: {time_sig}")
            
            elif token.startswith('keySignature-'):
                key_sig = self._parse_key_signature(token)
                if key_sig is not None:
                    key_signature = key_sig
                    logger.debug(f"Set key signature: {key_sig}")
            
            elif token.startswith('note-'):
                note_info = self._parse_note_token(token)
                if note_info:
                    midi_pitch, duration = note_info
                    
                    # Apply clef offset
                    midi_pitch += clef_offset
                    
                    # Ensure valid MIDI range
                    midi_pitch = max(0, min(127, midi_pitch))
                    
                    # Calculate note duration in seconds
                    note_duration = duration * beat_duration
                    
                    # Create note
                    note = pretty_midi.Note(
                        velocity=80,
                        pitch=midi_pitch,
                        start=current_time,
                        end=current_time + note_duration
                    )
                    instrument.notes.append(note)
                    
                    # Advance time
                    current_time += note_duration
                    
                    logger.debug(f"Added note: pitch={midi_pitch}, duration={note_duration:.3f}s")
            
            elif token.startswith('rest-'):
                rest_duration = self._parse_rest_token(token)
                if rest_duration:
                    # Calculate rest duration in seconds
                    rest_duration_sec = rest_duration * beat_duration
                    current_time += rest_duration_sec
                    logger.debug(f"Added rest: duration={rest_duration_sec:.3f}s")
            
            elif token == 'barline':
                # Barline doesn't affect timing, just marks measure boundaries
                logger.debug("Barline encountered")
                continue
            
            else:
                logger.debug(f"Unknown token: {token}")
        
        # Add instrument to MIDI
        midi.instruments.append(instrument)
        
        # Save if path provided
        if output_path:
            midi.write(output_path)
            logger.info(f"MIDI file saved to {output_path}")
        
        return midi
    
    def tokens_tensor_to_midi(
        self, 
        tokens_tensor: torch.Tensor, 
        vocabulary: Dict[int, str],
        output_path: Optional[str] = None
    ) -> pretty_midi.PrettyMIDI:
        """
        Convert token tensor to MIDI file.
        
        Args:
            tokens_tensor: Tensor of token IDs
            vocabulary: Mapping from token IDs to token strings
            output_path: Optional path to save MIDI file
            
        Returns:
            PrettyMIDI object
        """
        # Convert tensor to token list
        if tokens_tensor.dim() > 1:
            tokens_tensor = tokens_tensor[0]  # Take first sample from batch
        
        token_ids = tokens_tensor.cpu().numpy().tolist()
        
        # Convert IDs to tokens, filtering out special tokens
        tokens = []
        for token_id in token_ids:
            token = vocabulary.get(token_id, '<UNK>')
            
            # Stop at end token
            if token == '<END>':
                break
            
            # Skip special tokens
            if token in ['<PAD>', '<START>', '<UNK>']:
                continue
            
            tokens.append(token)
        
        logger.info(f"Converting {len(tokens)} semantic tokens to MIDI")
        logger.debug(f"First 10 tokens: {tokens[:10]}")
        
        return self.semantic_tokens_to_midi(tokens, output_path)

class AudioSynthesizer:
    """Synthesize audio from MIDI files using pretty_midi."""
    
    def __init__(self, sample_rate: int = 22050):
        """
        Initialize audio synthesizer.
        
        Args:
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
    
    def midi_to_audio(
        self, 
        midi: pretty_midi.PrettyMIDI, 
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Convert MIDI to audio array.
        
        Args:
            midi: PrettyMIDI object
            output_path: Optional path to save audio file
            
        Returns:
            Audio array
        """
        # Synthesize audio
        try:
            audio = midi.synthesize(fs=self.sample_rate)
            
            # Normalize audio
            if len(audio) > 0:
                audio = audio / np.max(np.abs(audio))
            else:
                logger.warning("Generated empty audio")
                audio = np.zeros(self.sample_rate)  # 1 second of silence
            
            # Save if path provided
            if output_path:
                sf.write(output_path, audio, self.sample_rate)
                logger.info(f"Audio file saved to {output_path}")
            
            return audio
            
        except Exception as e:
            logger.error(f"Error synthesizing audio: {e}")
            # Return silence on error
            return np.zeros(self.sample_rate)
    
    def tokens_to_audio(
        self,
        tokens: List[str],
        output_path: Optional[str] = None,
        midi_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Convert semantic tokens directly to audio.
        
        Args:
            tokens: List of semantic tokens
            output_path: Optional path to save audio file
            midi_path: Optional path to save intermediate MIDI file
            
        Returns:
            Audio array
        """
        # Convert to MIDI
        converter = SemanticToMIDIConverter()
        midi = converter.semantic_tokens_to_midi(tokens, midi_path)
        
        # Convert to audio
        return self.midi_to_audio(midi, output_path)

def create_sample_conversion():
    """Create a sample conversion for testing."""
    # Sample PrIMuS tokens (C major scale)
    sample_tokens = [
        'clef-G2',
        'keySignature-CM', 
        'timeSignature-4/4',
        'note-C4_quarter',
        'note-D4_quarter', 
        'note-E4_quarter',
        'note-F4_quarter',
        'barline',
        'note-G4_quarter',
        'note-A4_quarter',
        'note-B4_quarter', 
        'note-C5_quarter',
        'barline'
    ]
    
    # Convert to MIDI
    converter = SemanticToMIDIConverter()
    midi = converter.semantic_tokens_to_midi(sample_tokens, "test_sample.mid")
    
    # Convert to audio
    synthesizer = AudioSynthesizer()
    audio = synthesizer.midi_to_audio(midi, "test_sample.wav")
    
    print(f"🎵 Sample Conversion Test:")
    print(f"   - Tokens: {len(sample_tokens)}")
    print(f"   - MIDI notes: {len(midi.instruments[0].notes)}")
    print(f"   - Audio length: {len(audio)/22050:.2f} seconds")
    print(f"   - Files: test_sample.mid, test_sample.wav")
    
    return midi, audio

if __name__ == "__main__":
    # Test the conversion
    create_sample_conversion()

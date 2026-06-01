import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    Wav2Vec2Model, 
    Wav2Vec2FeatureExtractor,
    AutoModel, 
    AutoTokenizer
)
import librosa
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import os


# ============================================================================
# Dataset
# ============================================================================

class MultimodalDataset(Dataset):
    """
    Dataset for multimodal audio-text classification
    Expected structure:
    root/
        Malayalam/
            Audio/
                file1.wav
                file2.wav
            Text/
                transcripts.xlsx
        Tamil/
            Audio/
            Text/
        Telugu/
            Audio/
            Text/
    """
    
    def __init__(
        self, 
        root_dir: str,
        languages: List[str] = ['Malayalam', 'Tamil', 'Telugu'],
        audio_max_length: int = 160000,  # 10 seconds at 16kHz
        text_max_length: int = 128,
        sample_rate: int = 16000
    ):
        self.root_dir = Path(root_dir)
        self.languages = languages
        self.audio_max_length = audio_max_length
        self.text_max_length = text_max_length
        self.sample_rate = sample_rate
        
        # Load data
        self.data = self._load_data()
        
        # Initialize feature extractors
        self.audio_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )
        self.text_tokenizer = AutoTokenizer.from_pretrained(
            "ai4bharat/indic-bert"
        )
        
    def _load_data(self) -> List[Dict]:
        """Load all data from language folders"""
        all_data = []
        
        for lang in self.languages:
            lang_dir = self.root_dir / lang
            audio_dir = lang_dir / "Audio"
            text_dir = lang_dir / "Text"
            
            # Find Excel file in Text folder
            excel_files = list(text_dir.glob("*.xlsx"))
            if not excel_files:
                print(f"Warning: No Excel file found in {text_dir}")
                continue
                
            # Read transcripts
            df = pd.read_excel(excel_files[0])
            
            # Assuming Excel has columns: 'filename', 'transcript', 'labels'
            # Adjust column names as per your actual data
            for idx, row in df.iterrows():
                audio_path = audio_dir / row['filename']  # Adjust column name
                
                if audio_path.exists():
                    data_point = {
                        'audio_path': str(audio_path),
                        'text': row['transcript'],  # Adjust column name
                        'labels': self._parse_labels(row['labels']),  # Adjust column name
                        'language': lang
                    }
                    all_data.append(data_point)
                else:
                    print(f"Warning: Audio file not found: {audio_path}")
        
        return all_data
    
    def _parse_labels(self, label_str) -> torch.Tensor:
        """
        Parse labels from string/list to binary tensor
        Adjust this based on your label format
        Example: "0,1,0,1,0" or [0,1,0,1,0]
        """
        if isinstance(label_str, str):
            labels = [int(x) for x in label_str.split(',')]
        else:
            labels = label_str
        return torch.FloatTensor(labels)
    
    def _load_audio(self, audio_path: str) -> np.ndarray:
        """Load and preprocess audio"""
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Pad or truncate to fixed length
        if len(audio) > self.audio_max_length:
            audio = audio[:self.audio_max_length]
        else:
            audio = np.pad(audio, (0, self.audio_max_length - len(audio)))
            
        return audio
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # Load and process audio
        audio = self._load_audio(item['audio_path'])
        audio_inputs = self.audio_feature_extractor(
            audio,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True
        )
        
        # Process text
        text_inputs = self.text_tokenizer(
            item['text'],
            max_length=self.text_max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            'audio_input': audio_inputs.input_values.squeeze(0),
            'text_input_ids': text_inputs.input_ids.squeeze(0),
            'text_attention_mask': text_inputs.attention_mask.squeeze(0),
            'labels': item['labels'],
            'language': item['language']
        }


# ============================================================================
# Model Components
# ============================================================================

class AudioEncoder(nn.Module):
    """XLS-R encoder with attention pooling"""
    
    def __init__(self, hidden_size: int = 1024, dropout: float = 0.1):
        super().__init__()
        
        # Load pretrained XLS-R
        self.wav2vec = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )
        
        # Freeze some layers (optional - adjust as needed)
        # for param in self.wav2vec.feature_extractor.parameters():
        #     param.requires_grad = False
        
        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(self.wav2vec.config.hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        # Project to desired output size
        self.projection = nn.Linear(
            self.wav2vec.config.hidden_size, 
            hidden_size
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, audio_input: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio_input: [batch, audio_length]
        Returns:
            audio_features: [batch, 1024]
        """
        # Extract features from XLS-R
        outputs = self.wav2vec(audio_input)
        hidden_states = outputs.last_hidden_state  # [batch, time, 1024]
        
        # Attention pooling
        attn_weights = self.attention(hidden_states)  # [batch, time, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        pooled = torch.sum(hidden_states * attn_weights, dim=1)  # [batch, 1024]
        
        # Project and apply dropout
        output = self.projection(pooled)
        output = self.dropout(output)
        
        return output


class TextEncoder(nn.Module):
    """IndicBERT encoder with attention pooling"""
    
    def __init__(self, hidden_size: int = 768, dropout: float = 0.1):
        super().__init__()
        
        # Load pretrained IndicBERT
        self.bert = AutoModel.from_pretrained("ai4bharat/indic-bert")
        
        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
        Returns:
            text_features: [batch, 768]
        """
        # Get BERT outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden_states = outputs.last_hidden_state  # [batch, seq_len, 768]
        
        # Attention pooling (masked)
        attn_weights = self.attention(hidden_states)  # [batch, seq_len, 1]
        
        # Mask padded positions
        attn_weights = attn_weights.masked_fill(
            attention_mask.unsqueeze(-1) == 0, 
            float('-inf')
        )
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Weighted sum
        pooled = torch.sum(hidden_states * attn_weights, dim=1)  # [batch, 768]
        
        output = self.dropout(pooled)
        
        return output


class CrossModalAttention(nn.Module):
    """Cross-modal attention between audio and text"""
    
    def __init__(
        self, 
        audio_dim: int = 1024, 
        text_dim: int = 768,
        hidden_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Project to common dimension
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        # Multi-head cross attention
        self.cross_attn_a2t = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_t2a = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        self.final_norm = nn.LayerNorm(hidden_dim)
        
    def forward(
        self, 
        audio_features: torch.Tensor, 
        text_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            audio_features: [batch, 1024]
            text_features: [batch, 768]
        Returns:
            fused_features: [batch, 512]
        """
        # Project to common space
        a = self.audio_proj(audio_features).unsqueeze(1)  # [batch, 1, 512]
        t = self.text_proj(text_features).unsqueeze(1)    # [batch, 1, 512]
        
        # Audio attends to text
        a_to_t, _ = self.cross_attn_a2t(a, t, t)
        a_fused = self.norm1(a + a_to_t)
        
        # Text attends to audio
        t_to_a, _ = self.cross_attn_t2a(t, a, a)
        t_fused = self.norm2(t + t_to_a)
        
        # Concatenate and feed-forward
        fused = torch.cat([a_fused, t_fused], dim=-1).squeeze(1)  # [batch, 1024]
        fused = self.ffn(fused)  # [batch, 512]
        fused = self.final_norm(fused)
        
        return fused


class MultiLabelClassifier(nn.Module):
    """Multi-label classification head"""
    
    def __init__(
        self, 
        input_dim: int = 512, 
        num_labels: int = 10,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels)
        )
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [batch, 512]
        Returns:
            logits: [batch, num_labels]
        """
        return self.classifier(features)


# ============================================================================
# Complete Model
# ============================================================================

class MultimodalClassificationModel(nn.Module):
    """Complete multimodal audio-text classification model"""
    
    def __init__(
        self,
        num_labels: int = 10,
        audio_hidden: int = 1024,
        text_hidden: int = 768,
        fusion_hidden: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.audio_encoder = AudioEncoder(audio_hidden, dropout)
        self.text_encoder = TextEncoder(text_hidden, dropout)
        self.cross_modal_attn = CrossModalAttention(
            audio_hidden, text_hidden, fusion_hidden, num_heads, dropout
        )
        self.classifier = MultiLabelClassifier(
            fusion_hidden, num_labels, dropout
        )
        
    def forward(
        self,
        audio_input: torch.Tensor,
        text_input_ids: torch.Tensor,
        text_attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            audio_input: [batch, audio_length]
            text_input_ids: [batch, seq_len]
            text_attention_mask: [batch, seq_len]
        Returns:
            logits: [batch, num_labels]
        """
        # Encode modalities
        audio_features = self.audio_encoder(audio_input)  # [batch, 1024]
        text_features = self.text_encoder(
            text_input_ids, text_attention_mask
        )  # [batch, 768]
        
        # Cross-modal fusion
        fused_features = self.cross_modal_attn(
            audio_features, text_features
        )  # [batch, 512]
        
        # Classify
        logits = self.classifier(fused_features)  # [batch, num_labels]
        
        return logits


# ============================================================================
# Training
# ============================================================================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
):
    model.train()
    total_loss = 0
    
    for batch_idx, batch in enumerate(dataloader):
        # Move to device
        audio_input = batch['audio_input'].to(device)
        text_input_ids = batch['text_input_ids'].to(device)
        text_attention_mask = batch['text_attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(audio_input, text_input_ids, text_attention_mask)
        
        # Compute loss
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 10 == 0:
            print(f"Epoch {epoch} | Batch {batch_idx}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch} | Average Loss: {avg_loss:.4f}")
    
    return avg_loss


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            audio_input = batch['audio_input'].to(device)
            text_input_ids = batch['text_input_ids'].to(device)
            text_attention_mask = batch['text_attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(audio_input, text_input_ids, text_attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            # Get predictions (threshold at 0.5)
            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
    
    avg_loss = total_loss / len(dataloader)
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Calculate metrics (example: accuracy per label)
    accuracy = (all_preds == all_labels).float().mean().item()
    
    print(f"Validation Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}")
    
    return avg_loss, accuracy


# ============================================================================
# Main Training Script
# ============================================================================

def main():
    # Hyperparameters
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 20
    NUM_LABELS = 10  # Adjust based on your task
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data path
    DATA_ROOT = "./data"  # Adjust to your data path
    
    print(f"Using device: {DEVICE}")
    
    # Create datasets
    print("Loading dataset...")
    dataset = MultimodalDataset(
        root_dir=DATA_ROOT,
        languages=['Malayalam', 'Tamil', 'Telugu']
    )
    
    # Split train/val (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False,
        num_workers=4
    )
    
    # Create model
    print("Initializing model...")
    model = MultimodalClassificationModel(
        num_labels=NUM_LABELS,
        audio_hidden=1024,
        text_hidden=768,
        fusion_hidden=512,
        num_heads=8,
        dropout=0.1
    ).to(DEVICE)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5
    )
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'='*50}")
        
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE, epoch
        )
        
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, DEVICE
        )
        
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pt')
            print(f"Saved best model with val_loss: {val_loss:.4f}")
    
    print("\nTraining completed!")


if __name__ == "__main__":
    main()

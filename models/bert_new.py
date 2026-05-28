import torch
import torch.nn as nn
from typing import Optional
from torch.nn import CrossEntropyLoss
from dataclasses import dataclass
import torch.nn.functional as F
from transformers.models.bert.modeling_bert import BertForPreTrainingOutput, BertForPreTraining, BertModel, BertPreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPooling

@dataclass
class BertForPreTrainingWithMlmAndNspOutput(BertForPreTrainingOutput):
    mlm_loss: Optional[torch.FloatTensor] = None # added
    nsp_loss: Optional[torch.FloatTensor] = None # added
    
class BertForPreTrainingWithMlmAndNsp(BertForPreTraining):
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        next_sentence_label: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ): # add mlm_loss and nsp_loss based on BertForPreTraining, forward pass procedure remains the same
        bert_for_pretraining_output = super().forward(
            input_ids, attention_mask, token_type_ids, position_ids, head_mask, inputs_embeds, labels, next_sentence_label, output_attentions, output_hidden_states, return_dict=True
        )
        prediction_scores = bert_for_pretraining_output.prediction_logits
        seq_relationship_score = bert_for_pretraining_output.seq_relationship_logits
        loss_fct = CrossEntropyLoss()
        masked_lm_loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
        next_sentence_loss = loss_fct(seq_relationship_score.view(-1, 2), next_sentence_label.view(-1))
        return BertForPreTrainingWithMlmAndNspOutput(
            # loss = bert_for_pretraining_output.loss,
            loss = masked_lm_loss + 0 * next_sentence_loss,
            prediction_logits=prediction_scores,
            seq_relationship_logits=seq_relationship_score,
            hidden_states=bert_for_pretraining_output.hidden_states,
            attentions=bert_for_pretraining_output.attentions,
            mlm_loss=masked_lm_loss,
            nsp_loss=next_sentence_loss,
        )
    
class BertModelWithGraph(BertModel):
    def __init__(self, config):
        super().__init__(config)
        self.graph_type_id = 1 

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        graph_embeds=None,         # added
        graph_attention_mask=None, # added
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        if (input_ids is None) and (inputs_embeds is None):
            raise ValueError("input_ids or inputs_embeds are not provided")
        if graph_embeds is None:
            raise ValueError("graph_embeds are not provided")

        text_embeds = self.embeddings.word_embeddings(input_ids) if input_ids is not None else inputs_embeds
        text_length = text_embeds.size(1)

        graph_length = graph_embeds.size(1)
        if graph_embeds.size(-1) != self.config.hidden_size:
            raise ValueError("graph embedding dimension must be the same as bert hidden size")

        inputs_embeds = torch.cat([text_embeds, graph_embeds], dim=1)
        batch_size, total_length = inputs_embeds.shape[:2]

        if token_type_ids is None:
            text_type = torch.zeros(batch_size, text_length, dtype=torch.long, device=inputs_embeds.device)
            graph_type = torch.full((batch_size, graph_length), self.graph_type_id, dtype=torch.long, device=inputs_embeds.device)
            token_type_ids = torch.cat([text_type, graph_type], dim=1)

        if position_ids is None:
            position_ids = torch.arange(text_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            graph_positions = torch.zeros(batch_size, graph_length, dtype=torch.long, device=inputs_embeds.device)
            position_ids = torch.cat([position_ids, graph_positions], dim=1)

        if attention_mask is None and input_ids is not None:
            attention_mask = torch.ones_like(input_ids)
        if graph_attention_mask is None:
            graph_attention_mask = torch.ones(batch_size, graph_length, device=inputs_embeds.device)
        attention_mask = torch.cat([attention_mask, graph_attention_mask], dim=1)

        embedding_output = self.embeddings(
            input_ids=None,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )

        extended_attention_mask = self.get_extended_attention_mask(
            attention_mask, 
            (batch_size, total_length),
            device=inputs_embeds.device
        )

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None

        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

class BertForPreTrainingWithMlmAndNspWithGraph(BertForPreTrainingWithMlmAndNsp):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModelWithGraph(config)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        graph_embeds: Optional[torch.Tensor] = None,
        graph_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        next_sentence_label: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ): 
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            graph_embeds=graph_embeds,
            graph_attention_mask=graph_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        sequence_output = outputs.last_hidden_state
        pooled_output = outputs.pooler_output

        prediction_scores, seq_relationship_score = self.cls(sequence_output, pooled_output)

        total_loss = None
        mlm_loss = None
        nsp_loss = None
        
        if labels is not None and next_sentence_label is not None:
            loss_fct = nn.CrossEntropyLoss()
            mlm_loss = loss_fct(prediction_scores[:, :labels.shape[1], :].contiguous().view(-1, self.config.vocab_size), labels.view(-1))
            nsp_loss = loss_fct(seq_relationship_score.view(-1, 2), next_sentence_label.view(-1))
            total_loss = mlm_loss + nsp_loss

        return BertForPreTrainingWithMlmAndNspOutput(
            loss=total_loss,
            prediction_logits=prediction_scores,
            seq_relationship_logits=seq_relationship_score,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            mlm_loss=mlm_loss,
            nsp_loss=nsp_loss,
        )
